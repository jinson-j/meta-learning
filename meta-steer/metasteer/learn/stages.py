"""Training stages that run before meta-training. All use expert demos (TRAINING TIME ONLY).

  collect_demos  noisy-expert demos on the base families B
  train_base     frozen base flow policy (pooled B demos, no task id)
  train_proxy    latent-conditioned steering proxy + per-family context bank (null context by dropout)
  pretrain_phi   Phi by progress-ranking along expert demos (later state > earlier state)
  import_legacy  adopt base.pt / latent.pt produced by the research testbed (same weights, new checkpoint layout)"""
from __future__ import annotations
import multiprocessing as mp, os, shutil, time
import numpy as np
import torch
import torch.nn.functional as Fn
from metasteer.data import demos as DM
from metasteer.envs import meta_world
from metasteer.models import flow as F, proposer as PH, proxy as PX


def demo_dir(cfg, paths):
    return cfg.demos.dir or paths["demos"]


def collect_demos(cfg, families, paths, log=None):
    tasks = meta_world.load_tasks("train", cfg.paths.cache_dir, cfg.env.task_seed)
    d = demo_dir(cfg, paths)
    jobs = [dict(name=f, tasks=tasks[f], n_per=cfg.demos.n_per_family, cap=cfg.demos.attempt_cap, noise=cfg.demos.noise, tail=cfg.demos.tail,
                 horizon=cfg.env.horizon, seed=cfg.runtime.seed, out_path=DM.demo_path(d, f)) for f in families]
    if cfg.env.n_workers > 0 and len(jobs) > 1:
        with mp.get_context(cfg.env.mp_start).Pool(min(cfg.env.n_workers, len(jobs))) as pool:
            results = pool.map(DM.collect_family, jobs)
    else:
        results = [DM.collect_family(j) for j in jobs]
    for r in results:
        if log:
            log.log(stage="demos", **r)
        if r.get("error"):
            raise RuntimeError(f"demo collection failed for {r['name']}: {r['error']}")
    return results


def _cos_lr(base_lr, s, steps):
    return base_lr * 0.5 * (1 + np.cos(np.pi * s / steps)) + 1e-5


def train_base(cfg, families, paths, device, cp, log=None):
    """Flow-matching on pooled B demos. Resumable (cp['base_resume'])."""
    p, bc = cfg.policy, cfg.base
    D = DM.load_demos(demo_dir(cfg, paths), families, cfg.demos.val_eps_per_family)
    chunks = F.make_chunks(D["act"], D["ep"], p.chunk_h)
    tr = ~D["isval"]
    assert tr.sum() > 0, "no training steps left after holding out validation episodes (lower demos.val_eps_per_family)"
    nrm = F.Normalizer(D["obs"][tr])
    on = torch.from_numpy(nrm(D["obs"])).to(device); ct = torch.from_numpy(chunks).to(device)
    tri = torch.nonzero(torch.from_numpy(tr)).flatten().to(device); vai = torch.nonzero(torch.from_numpy(~tr)).flatten().to(device)
    net = F.FlowNet(p.base_hidden, p.base_depth, p.chunk_h).to(device)
    opt = torch.optim.AdamW(net.parameters(), bc.lr, weight_decay=bc.weight_decay)
    s0 = 0
    if os.path.exists(cp["base_resume"]):
        c = torch.load(cp["base_resume"], map_location=device, weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); s0 = c["step"]
        nrm = F.Normalizer.from_state(c["norm"]); on = torch.from_numpy(nrm(D["obs"])).to(device)
    torch.manual_seed(cfg.runtime.seed + s0)
    t0, last = time.time(), None
    for s in range(s0, bc.steps):
        for g in opt.param_groups:
            g["lr"] = _cos_lr(bc.lr, s, bc.steps)
        idx = tri[torch.randint(len(tri), (min(bc.batch, len(tri)),), device=device)]
        loss = F.fm_loss(net, on[idx], ct[idx])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        last = float(loss.detach())
        if (s + 1) % bc.ckpt_every == 0 or s + 1 == bc.steps:
            vl = None
            if len(vai):
                with torch.no_grad():
                    vi = vai[torch.randperm(len(vai), device=device)[:4096]]; vl = float(F.fm_loss(net, on[vi], ct[vi]))
            if log:
                log.log(stage="base", step=s + 1, train=last, val=vl, secs=round(time.time() - t0))
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=s + 1, norm=nrm.state()), cp["base_resume"])
    F.save_base(cp["base"], net, nrm, bc.steps, p.base_hidden, p.base_depth)
    return dict(final_train=last, steps=bc.steps, n_train_steps=int(tr.sum()), n_families=len(families))


def train_proxy(cfg, families, paths, device, cp, log=None):
    """Latent-conditioned proxy f(obs, x, t; z) with per-family contexts E and a learned null context (z = 0 via context dropout, p_null)."""
    p, pc = cfg.policy, cfg.proxy
    base, nrm = F.load_base(cp["base"], device, p.base_hidden, p.base_depth, p.chunk_h)
    D = DM.load_demos(demo_dir(cfg, paths), families, 0)
    chunks = torch.from_numpy(F.make_chunks(D["act"], D["ep"], p.chunk_h)).to(device); on = torch.from_numpy(nrm(D["obs"])).to(device)
    fam = torch.from_numpy(D["fam"]).to(device)
    torch.manual_seed(cfg.runtime.seed)
    net = PX.LatentFlowNet(p.ctx_dim, p.proxy_hidden, p.proxy_depth, p.chunk_h).to(device)
    E = torch.nn.Parameter(torch.randn(len(families), p.ctx_dim, device=device))
    opt = torch.optim.AdamW([dict(params=net.parameters(), weight_decay=pc.weight_decay), dict(params=[E], weight_decay=0.0)], pc.lr)
    t0 = time.time()
    for s in range(pc.steps):
        for g in opt.param_groups:
            g["lr"] = _cos_lr(pc.lr, s, pc.steps)
        bs = min(pc.batch, len(on)); idx = torch.randint(len(on), (bs,), device=device); zk = E[fam[idx]]; u = torch.rand(bs, device=device)
        # context augmentation: 50% perturbed own context, 30% scaled own context, 20% exact; then context dropout to the null context
        z = torch.where((u < 0.5)[:, None], zk + 0.2 * torch.randn_like(zk), torch.where((u < 0.8)[:, None], (0.3 + 0.7 * torch.rand(bs, 1, device=device)) * zk, zk))
        z = torch.where((torch.rand(bs, device=device) < pc.p_null)[:, None], torch.zeros_like(z), z)
        loss = PX.fm_loss_z(net, on[idx], chunks[idx], z)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if (s + 1) % pc.log_every == 0 or s + 1 == pc.steps:
            with torch.no_grad():
                vi = torch.randint(len(on), (min(8192, len(on)),), device=device); zz = E[fam[vi]]
                lm = float(PX.fm_loss_z(net, on[vi], chunks[vi], zz)); ln = float(PX.fm_loss_z(net, on[vi], chunks[vi], torch.zeros_like(zz)))
            if log:
                log.log(stage="proxy", step=s + 1, train=float(loss.detach()), loss_own_ctx=lm, loss_null_ctx=ln, secs=round(time.time() - t0))
    Ek = E.detach()
    rms = float(Ek.pow(2).mean().sqrt())
    bank = PX.ContextBank(Ek, list(families), rms)
    PX.save_proxy(cp["proxy"], net, bank, p.proxy_hidden, p.proxy_depth)
    return dict(rms=rms, n_ctx=len(families), loss_own_ctx=lm, loss_null_ctx=ln)


def pretrain_phi(cfg, families, paths, device, cp, log=None):
    """Progress ranking: for pairs (earlier, later) of states of the same expert demo before its first success, train Phi(later) > Phi(earlier).
    Uses the last val episodes of each family as a held-out accuracy check. A learned, non-hand-designed starting point for Phi."""
    pc = cfg.phi
    D = DM.load_demos(demo_dir(cfg, paths), families, cfg.demos.val_eps_per_family)
    obs = torch.from_numpy(D["obs"]).to(device)
    rng = np.random.default_rng(cfg.runtime.seed + 4242); torch.manual_seed(cfg.runtime.seed + 4242)
    phi = PH.PhiNet(pc.hidden, pc.depth).to(device)
    out = dict(steps=pc.pretrain_steps)
    if pc.pretrain_steps > 0:
        opt = torch.optim.AdamW(phi.parameters(), pc.lr, weight_decay=pc.weight_decay)
        tr = dict(ep=D["ep"], succ_step=D["succ_step"], use=~D["isval"])
        va = dict(ep=D["ep"], succ_step=D["succ_step"], use=D["isval"])
        for s in range(pc.pretrain_steps):
            i, j = PH.demo_progress_pairs(tr, rng, pc.pretrain_batch, pc.pretrain_min_gap)
            Di, Dj = phi(obs[i]), phi(obs[j])
            loss = Fn.softplus(-(Dj - Di) / pc.rank_tau).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(phi.parameters(), 5.0); opt.step()
            if (s + 1) % max(1, pc.pretrain_steps // 5) == 0 or s + 1 == pc.pretrain_steps:
                acc = None
                try:
                    with torch.no_grad():
                        vi, vj = PH.demo_progress_pairs(va, np.random.default_rng(0), 4096, pc.pretrain_min_gap)
                        acc = float((phi(obs[vj]) > phi(obs[vi])).float().mean())
                except ValueError:
                    pass                                   # tiny runs may have no eligible validation pairs
                if log:
                    log.log(stage="phi_pretrain", step=s + 1, loss=float(loss.detach()), val_pair_acc=acc)
                out.update(final_loss=float(loss.detach()), val_pair_acc=acc)
    PH.save_phi(cp["phi_pre"], phi.eval(), pc.hidden, pc.depth, extra=dict(pretrain=out))
    return out


def import_legacy(legacy_root, cp):
    """Adopt the research testbed's trained base policy and latent proxy (cache/base.pt, cache/latent.pt) without retraining."""
    src_b, src_p = os.path.join(legacy_root, "cache", "base.pt"), os.path.join(legacy_root, "cache", "latent.pt")
    for s in (src_b, src_p):
        if not os.path.exists(s):
            raise FileNotFoundError(s)
    os.makedirs(os.path.dirname(cp["base"]), exist_ok=True)
    shutil.copy(src_b, cp["base"]); shutil.copy(src_p, cp["proxy"])
    return dict(base=cp["base"], proxy=cp["proxy"])
