"""Adapt the frozen policy on a set of tasks (520-episode budget, success flag only) and write per-task JSON results.
usage: python src/evaluate.py MODE TASKS WORKERS   (MODE: test | ood | train; TASKS: test5 | ood5 | comma-separated names)"""

import sys, os, time, json, copy, hashlib, warnings

warnings.filterwarnings("ignore")
SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
REPO = os.environ.get("MSTEER_SRC", ROOT + "/meta-steer")
for p in (REPO, SRC, SRC + "/kitchen"):
    sys.path.insert(0, p)
os.environ.setdefault("MS_THREADS", "1")
from msteer import envs

envs.ROOT = ROOT
import numpy as np, torch
from multiprocessing import get_context, current_process
from msteer import flow, zlearn2
from msteer.latent import make_extra_v_latent as mk
from msteer.latent_film import LatentFiLMNet
from msteer.zlearn import centered_ranks
import planner

MODE = sys.argv[1]
G, M, SIGMA, LR, BUDGET, N_EVAL, N_SEL = 8, 2, 0.5, 0.1, 520, 20, 16
OUT = f"{ROOT}/results/{MODE}"
os.makedirs(OUT, exist_ok=True)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None
BAR = None
BAR_TASK = ""


def tick(n=1):
    if BAR is not None:
        BAR.update(n)


def stage(label):
    if BAR is not None:
        BAR.set_description(f"{BAR_TASK} | {label}")


def set_total(total):
    if BAR is not None:
        BAR.total = total
        BAR.refresh()


def es_episodes(n0):
    return (BUDGET - n0) // (M * G) * (M * G) + 2 * N_EVAL


def ours_episodes():
    return N_SEL + N_EVAL + es_episodes(N_SEL)


def config_hash():
    h = hashlib.sha256()
    for f in (
        f"{ROOT}/checkpoints/final.pt",
        f"{SRC}/evaluate.py",
        f"{SRC}/planner.py",
    ):
        h.update(os.path.basename(f).encode())
        h.update(open(f, "rb").read())
    return h.hexdigest()


def enable_envs():
    if MODE == "ood":
        import cx_lib

        cx_lib.enable_cx()
        return
    if MODE == "test":
        import metaworld
        from metaworld.env_dict import ML45_V3

        b = metaworld.ML45(seed=0)
        by = {}
        for t in b.test_tasks:
            by.setdefault(t.env_name, []).append(t)
        og, ol = envs.get_env, envs.load_tasks

        def get_env(name):
            if name in ML45_V3["test"]:
                if name not in envs._ENVS:
                    envs._ENVS[name] = ML45_V3["test"][name]()
                return envs._ENVS[name]
            return og(name)

        def load_tasks():
            d = dict(ol())
            d.update(by)
            return d

        envs.get_env, envs.load_tasks = get_env, load_tasks


def load_final():
    ck = torch.load(f"{ROOT}/checkpoints/final.pt", weights_only=False)
    base = flow.FlowNet()
    base.load_state_dict(ck["base"]["net"])
    base.eval()
    nrm = flow.Normalizer.from_state(ck["base"]["norm"])
    s = ck["steerer"]
    ln = LatentFiLMNet(dz=s["dz"], hidden=s["hidden"], depth=3)
    ln.load_state_dict(s["net"])
    ln.eval()
    [x.requires_grad_(False) for x in list(base.parameters()) + list(ln.parameters())]
    ens = []
    for sd in ck["planner"]:
        m = planner.Planner(ck["planner_cv"])
        m.load_state_dict(sd)
        m.eval()
        ens.append(m)
    return base, nrm, ln, s["E"], s["rms"], ens, ck["x0_mu"], ck["x0_sd"]


class Sys:
    def __init__(s, name):
        s.name = name
        s.base, s.nrm, s.ln, s.E, s.rms, s.ens, s.mu0, s.sd0 = load_final()
        s.DZ = s.ln.dz
        s.tasks = envs.load_tasks()
        s.ev, s.pool = envs.eval_and_adapt_tasks(name, s.tasks, N_EVAL)
        s.Ew = torch.cat(
            [
                torch.cat([s.E / s.rms, torch.zeros(len(s.E), 1)], 1),
                torch.zeros(1, s.DZ + 1),
            ],
            0,
        )

    def gam(s, v):
        return float(np.clip(2.0 * np.exp(0.5 * float(v[s.DZ])), 0.5, 8.0))

    def pol(s, v, seed):
        v = v.detach().float()
        return flow.FlowPolicy(
            s.base, s.nrm, extra_v_fn=mk(s.ln, v[: s.DZ] * s.rms, s.gam(v)), seed=seed
        )

    def evf(s, v):
        out = []
        for j, tk in enumerate(s.ev):
            out.append(
                envs.run_episode(
                    s.name, tk, s.pol(v, 1000 + j), seed=j, stop_after_success=0
                )["success"]
            )
            tick()
        return np.array(out, float)

    def run(s, v, ti, seed):
        r = envs.run_episode(
            s.name,
            s.pool[ti % len(s.pool)],
            s.pol(v, seed),
            seed=seed % 100000,
            record=True,
        )
        o = planner.outcome(r["obs"], r["success"])
        tick()
        return float(r["success"]), o


def es(sy, mu0, key, log, n0, rng_state, label):
    rng = np.random.default_rng(0)
    rng.bit_generator.state = copy.deepcopy(rng_state)
    torch.manual_seed(0)
    dz = len(mu0)
    mu = torch.nn.Parameter(mu0.clone().float())
    opt = torch.optim.Adam([mu], lr=LR)
    n = n0
    ctr = 0
    ck = {}
    while n + M * G <= BUDGET:
        g = torch.zeros(dz)
        for m in range(M):
            ti = int(rng.integers(len(sy.pool)))
            e = torch.randn(
                G // 2,
                dz,
                generator=torch.Generator().manual_seed(int(rng.integers(1 << 30))),
            )
            eps = torch.cat([e, -e])
            S, D = [], []
            for i in range(G):
                ctr += 1
                v = mu.detach() + SIGMA * eps[i]
                seed = 10_000 + ctr
                s_, o = sy.run(v, ti, seed)
                S.append(s_)
                D.append(float(o[:5].mean()) if key == "stage" else 0.0)
                log.append(
                    dict(arm=label, v=v.tolist(), ti=ti, seed=seed, o=o.tolist())
                )
            A = torch.tensor(centered_ranks(S, np.array(D), 0.01), dtype=torch.float32)[
                :, None
            ]
            g += (A * eps).sum(0)
        n += M * G
        opt.zero_grad()
        mu.grad = -(g / (M * G)) / SIGMA
        opt.step()
        if "mid" not in ck and n >= 264:
            ck["mid"] = dict(n=n, per=sy.evf(mu.detach().clone()).tolist())
    ck["final"] = dict(n=n, per=sy.evf(mu.detach().clone()).tolist())
    ck["mu"] = mu.detach().tolist()
    return ck


def job(name):
    p = f"{OUT}/{name}.json"
    if os.path.exists(p):
        return name, "cached"
    global BAR, BAR_TASK
    torch.set_num_threads(1)
    enable_envs()
    BAR_TASK = name
    if tqdm is not None:
        BAR = tqdm(
            total=N_EVAL * 4 + BUDGET + ours_episodes(),
            desc=f"{name} | loading",
            unit="ep",
            position=(current_process()._identity or (1,))[0] - 1,
            dynamic_ncols=True,
        )
    sy = Sys(name)
    stage("null policy")
    t0 = time.time()
    res = dict(task=name, mode=MODE, budget=BUDGET, config_sha256=config_hash())
    null = torch.zeros(sy.DZ + 1)
    res["null_eval"] = float(sy.evf(null).mean())

    logB = []
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    def runner_rec(v, task, s):
        i = next(k for k, t in enumerate(sy.pool) if t is task)
        s_, o = sy.run(v, i, s)
        logB.append(dict(arm="BASE", v=v.tolist(), ti=i, seed=int(s), o=o.tolist()))
        return s_, 0.0

    stage("retrieval")
    best, n_ret, info = zlearn2.retrieve(
        sy.pool, runner_rec, sy.Ew, rng, dense_round=0.01
    )
    st = copy.deepcopy(rng.bit_generator.state)
    vB = sy.Ew[best].clone()
    set_total(BAR.n + N_EVAL + es_episodes(n_ret) + ours_episodes() if BAR is not None else 0)
    stage("MetaSteer adapt")
    perR = sy.evf(vB)
    ckB = es(sy, vB, "success", logB, n_ret, st, "BASE")
    res["BASE"] = dict(
        retrieved=int(best),
        n_sel=n_ret,
        sel_eval=float(perR.mean()),
        mid=float(np.mean(ckB["mid"]["per"])),
        final=float(np.mean(ckB["final"]["per"])),
        per_final=ckB["final"]["per"],
        mu=ckB["mu"],
        first_success=next((i for i, e in enumerate(logB) if e["o"][5] > 0), None),
    )
    res["logB"] = logB

    logO = []
    ob = envs.reset(name, sy.pool[0], 0)[1]
    x0n = torch.from_numpy((ob - sy.mu0) / sy.sd0).float().clamp(-6, 6)
    hc, ho, tried = [], [], np.zeros(len(sy.Ew))
    stage("planner select")
    for k in range(N_SEL):
        c = planner.acquire(sy.ens, x0n, hc, ho, tried)
        s_, o = sy.run(sy.Ew[c], k, 20_000 + k)
        hc.append(c)
        ho.append(torch.from_numpy(o))
        tried[c] += 1
        logO.append(
            dict(
                arm="OURS",
                v=sy.Ew[c].tolist(),
                ti=k,
                seed=20_000 + k,
                o=o.tolist(),
                ctx=int(c),
            )
        )
    c = planner.recommend(sy.ens, x0n, hc, ho)
    vO = sy.Ew[c].clone()
    perS = sy.evf(vO)
    rng2 = np.random.default_rng(0)
    torch.manual_seed(0)
    st2 = copy.deepcopy(rng2.bit_generator.state)
    stage("planner adapt")
    ckO = es(sy, vO, "stage", logO, N_SEL, st2, "OURS")
    res["OURS"] = dict(
        selected=int(c),
        n_sel=N_SEL,
        sel_eval=float(perS.mean()),
        mid=float(np.mean(ckO["mid"]["per"])),
        final=float(np.mean(ckO["final"]["per"])),
        per_final=ckO["final"]["per"],
        mu=ckO["mu"],
        first_success=next((i for i, e in enumerate(logO) if e["o"][5] > 0), None),
    )
    res["logO"] = logO
    res["secs"] = round(time.time() - t0)
    json.dump(res, open(p, "w"))
    if BAR is not None:
        BAR.close()
        BAR = None
    return (
        name,
        f"null {res['null_eval']:.2f} | MetaSteer sel {res['BASE']['sel_eval']:.2f} final {res['BASE']['final']:.2f} | planner sel {res['OURS']['sel_eval']:.2f} final {res['OURS']['final']:.2f} ({res['secs']}s)",
    )


if __name__ == "__main__":
    tl, W = sys.argv[2], int(sys.argv[3])
    ts = (
        [
            "bin-picking-v3",
            "box-close-v3",
            "door-lock-v3",
            "door-unlock-v3",
            "hand-insert-v3",
        ]
        if tl == "test5"
        else (
            [
                "kt-mug-shelf",
                "kt-plate-shelf",
                "kt-mug-plate",
                "kt-mug-drawer",
                "kt-open-and-stow",
            ]
            if tl == "ood5"
            else tl.split(",")
        )
    )
    with get_context("spawn").Pool(W) as pool:
        for n, r in pool.imap_unordered(job, ts):
            print(n, r, flush=True)
