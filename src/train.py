"""Train every stage: base flow policy, steerer + context bank, planner data, learned planner. usage: python src/train.py [--smoke]"""

import sys, os, time, json, warnings, glob

warnings.filterwarnings("ignore")
SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
REPO = os.environ.get("MSTEER_SRC", ROOT + "/meta-steer")
sys.path.insert(0, REPO)
sys.path.insert(0, SRC)
os.environ.setdefault("MS_THREADS", "1")
from msteer import envs

envs.ROOT = ROOT
import numpy as np, torch
from multiprocessing import get_context
from msteer import flow, common
from msteer.data import load_demos
from msteer.latent import fm_loss_z, make_extra_v_latent
from msteer.latent_film import LatentFiLMNet
import planner

SMOKE = "--smoke" in sys.argv
CK = os.path.join(ROOT, "checkpoints")
os.makedirs(CK, exist_ok=True)
FAMS = json.load(open(ROOT + "/data/splits.json"))["fold0"]["support30"]
STEPS_BASE, STEPS_LAT, BS = (60, 60, 64) if SMOKE else (32000, 24000, 512)
DZ = 16
HIDDEN = 256


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stage1():
    p = f"{CK}/base.pt"
    if os.path.exists(p):
        return
    torch.set_num_threads(2)
    D = load_demos(FAMS)
    chunks = flow.make_chunks(D["act"], D["ep"])
    tr = ~D["isval"]
    nrm = flow.Normalizer(D["obs"][tr])
    on = torch.from_numpy(nrm(D["obs"]))
    ct = torch.from_numpy(chunks)
    tri = torch.from_numpy(np.flatnonzero(tr))
    torch.manual_seed(0)
    net = flow.FlowNet()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    t0 = time.time()
    log(
        "stage1 base:",
        len(FAMS),
        "families,",
        len(tri),
        "samples,",
        sum(x.numel() for x in net.parameters()),
        "params",
    )
    for s in range(STEPS_BASE):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + np.cos(np.pi * s / STEPS_BASE)) + 1e-5
        idx = tri[torch.randint(len(tri), (BS,))]
        l = flow.fm_loss(net, on[idx], ct[idx])
        opt.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (s + 1) % 2000 == 0:
            log(
                f"  base step {s+1}/{STEPS_BASE} loss {float(l):.4f} ({time.time()-t0:.0f}s)"
            )
    torch.save(dict(net=net.state_dict(), norm=nrm.state(), step=STEPS_BASE), p)


def stage2():
    p = f"{CK}/steerer.pt"
    if os.path.exists(p):
        return
    torch.set_num_threads(2)
    D0 = load_demos(FAMS)
    nrm = flow.Normalizer(D0["obs"][~D0["isval"]])
    D = load_demos(FAMS, val_eps_per_family=0)
    chunks = torch.from_numpy(flow.make_chunks(D["act"], D["ep"]))
    on = torch.from_numpy(nrm(D["obs"]))
    fam = torch.from_numpy(D["fam"])
    torch.manual_seed(0)
    net = LatentFiLMNet(dz=DZ, hidden=HIDDEN, depth=3)
    E = torch.nn.Parameter(torch.randn(len(FAMS), DZ))
    opt = torch.optim.AdamW(
        [
            dict(params=net.parameters(), weight_decay=1e-4),
            dict(params=[E], weight_decay=0.0),
        ],
        1e-3,
    )
    t0 = time.time()
    log(
        "stage2 steerer:",
        sum(x.numel() for x in net.parameters()),
        "params + bank",
        tuple(E.shape),
        "(base frozen: the steerer's loss is computed on the normalised demos, base weights are not part of this optimiser)",
    )
    for s in range(STEPS_LAT):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + np.cos(np.pi * s / STEPS_LAT)) + 1e-5
        idx = torch.randint(len(on), (BS,))
        zk = E[fam[idx]]
        u = torch.rand(BS)
        z = torch.where(
            (u < 0.5)[:, None],
            zk + 0.2 * torch.randn_like(zk),
            torch.where((u < 0.8)[:, None], (0.3 + 0.7 * torch.rand(BS, 1)) * zk, zk),
        )
        z = torch.where((torch.rand(BS) < 0.2)[:, None], torch.zeros_like(z), z)
        l = fm_loss_z(net, on[idx], chunks[idx], z)
        opt.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (s + 1) % 2000 == 0:
            log(
                f"  steerer step {s+1}/{STEPS_LAT} loss {float(l):.4f} ({time.time()-t0:.0f}s)"
            )
    Ek = E.detach()
    rms = float(Ek.pow(2).mean().sqrt())
    torch.save(
        dict(
            net=net.state_dict(),
            E=Ek,
            names=FAMS,
            dz=DZ,
            hidden=HIDDEN,
            rms=rms,
            arch="film",
        ),
        p,
    )


def load_system():
    b = torch.load(f"{CK}/base.pt", weights_only=False)
    base = flow.FlowNet()
    base.load_state_dict(b["net"])
    base.eval()
    nrm = flow.Normalizer.from_state(b["norm"])
    [x.requires_grad_(False) for x in base.parameters()]
    s = torch.load(f"{CK}/steerer.pt", weights_only=False)
    ln = LatentFiLMNet(dz=s["dz"], hidden=s["hidden"], depth=3)
    ln.load_state_dict(s["net"])
    ln.eval()
    [x.requires_grad_(False) for x in ln.parameters()]
    return base, nrm, ln, s["E"], s["rms"], s["names"]


def collect_job(name):
    p = f"{CK}/rollouts/{name}.npz"
    if os.path.exists(p):
        return name
    torch.set_num_threads(1)
    base, nrm, ln, E, rms, names = load_system()
    tasks = envs.load_tasks()
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20)
    DZ_ = ln.dz
    gam = lambda v: float(np.clip(2.0 * np.exp(0.5 * float(v[DZ_])), 0.5, 8.0))
    Ew = torch.cat(
        [torch.cat([E / rms, torch.zeros(len(E), 1)], 1), torch.zeros(1, DZ_ + 1)], 0
    )
    O, S, K, J = [], [], [], []
    for ci in range(len(Ew)):
        for j in range(2):
            v = Ew[ci].detach().float()
            pol = flow.FlowPolicy(
                base,
                nrm,
                extra_v_fn=make_extra_v_latent(ln, v[:DZ_] * rms, gam(v)),
                seed=100 + j,
            )
            r = envs.run_episode(
                name,
                pool[(7 * j + 3) % len(pool)],
                pol,
                seed=j,
                stop_after_success=0,
                record=True,
            )
            O.append(r["obs"])
            S.append(r["success"])
            K.append(ci)
            J.append(j)
    L = max(len(x) for x in O)
    Op = np.zeros((len(O), L, 39), np.float32)
    Ln = np.array([len(x) for x in O])
    for i, o in enumerate(O):
        Op[i, : len(o)] = o
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(
        p, obs=Op, len=Ln, succ=np.array(S), ctx=np.array(K), inst=np.array(J)
    )
    return name


def stage3():
    log(
        "stage3 planner data: rollouts of the frozen system, every context x every train family x 2 instances"
    )
    with get_context("spawn").Pool(2) as pool:
        for n in pool.imap_unordered(collect_job, FAMS[:2] if SMOKE else FAMS):
            log("  collected", n)


def stage4():
    p = f"{CK}/final.pt"
    if os.path.exists(p):
        return
    torch.set_num_threads(2)
    base_sd = torch.load(f"{CK}/base.pt", weights_only=False)
    st = torch.load(f"{CK}/steerer.pt", weights_only=False)
    CV = planner.context_vectors(st["E"], st["rms"])
    nc = len(CV)
    T, X0, fams = [], [], []
    for n in (FAMS[:2] if SMOKE else FAMS):
        d = np.load(f"{CK}/rollouts/{n}.npz")
        t = np.zeros((nc, 2, planner.NOUT), np.float32)
        x0 = np.zeros((2, 39), np.float32)
        for i in range(len(d["len"])):
            t[d["ctx"][i], d["inst"][i]] = planner.outcome(
                d["obs"][i, : d["len"][i]], d["succ"][i]
            )
            x0[d["inst"][i]] = d["obs"][i, 0]
        T.append(t)
        X0.append(x0.mean(0))
        fams.append(n)
    T = np.stack(T)
    X0 = np.stack(X0)
    mu0, sd0 = X0.mean(0), np.maximum(X0.std(0), 0.05)
    X0n = torch.from_numpy((X0 - mu0) / sd0).float().clamp(-6, 6)
    Tt = torch.from_numpy(T)
    tr = list(range(len(fams)))
    log(
        "stage4 learned planner on",
        len(fams),
        "families; mean success of a random (family, context):",
        round(float(T[..., 5].mean()), 3),
    )
    ens = [
        planner.train_planner(CV, X0n, Tt, tr, s, steps=60 if SMOKE else 3000)
        for s in range(5)
    ]
    torch.save(
        dict(
            base=base_sd,
            steerer=st,
            planner=[m.state_dict() for m in ens],
            planner_cv=CV,
            x0_mu=mu0,
            x0_sd=sd0,
            families=fams,
            config=dict(steps_base=STEPS_BASE, steps_lat=STEPS_LAT, bs=BS),
        ),
        p,
    )
    log("saved", p)


if __name__ == "__main__":
    t0 = time.time()
    stage1()
    stage2()
    stage3()
    stage4()
    log(f"DONE in {time.time()-t0:.0f}s")
