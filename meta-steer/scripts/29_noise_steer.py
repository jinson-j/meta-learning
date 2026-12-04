"""Section N: noise-space steering of the frozen base (DSRL-style) with the same ES inner loop, alone and jointly with the latent context.
The searched vector v is whitened: z = rms * v[:16] (latent context, gamma applied), w = v[16:] (constant offset added to the flow's N(0, I) input noise
for every chunk of the episode). nz = noise only (v = w, base start); joint_g2 = [z, w], warm start z from retrieval, gamma 2.
Return: FAM7 -> env key (success, dense) as section G; FLAT-5 -> (success, dPhi) as phase 2 / H. usage: python scripts/29_noise_steer.py [workers] [conds] [seeds]
Concepts: DSRL (Wagenmaker et al. 2025: RL over the input noise of a frozen diffusion policy), ES with centered ranks. Ours: a constant per-episode noise
offset as a coherent exploration variable searched by the group-relative ES of msteer/zlearn2.py, and its combination with latent PPS-style steering."""
import sys, os, time, warnings, csv, json; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MS_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed

FAM7 = ["drawer-open-v3", "drawer-close-v3", "button-press-v3", "dial-turn-v3", "coffee-pull-v3", "sweep-v3", "sweep-into-v3"]
F5 = ["pick-place-v3", "pick-place-wall-v3", "shelf-place-v3", "stick-pull-v3", "stick-push-v3"]
CONDS = {"nz": dict(joint=False, gamma=0.0, warm=False), "joint_g2": dict(joint=True, gamma=2.0, warm=True)}
EVAL_AT = (0, 64, 128, 256, 512)
_M = {}

def job(cond, name, seed):
    import numpy as np, torch
    from msteer import envs, common, flow, zlearn2, returns
    from msteer.latent import make_extra_v_latent
    if not _M:
        _M["base"], _M["nrm"], _, _ = common.load_models(); _M["lat"] = common.load_latent(""); _M["tasks"] = envs.load_tasks()
    base, nrm, tasks = _M["base"], _M["nrm"], _M["tasks"]; lnet, E, names, rms = _M["lat"]; cfg = CONDS[cond]; phi = returns.phi_slots
    shaped = name in F5; DZ = lnet.dz; DW = flow.H * flow.ACT_DIM; t0 = time.time()

    class NoisePolicy(flow.FlowPolicy):
        def __init__(self, w, **kw): super().__init__(**kw); self.w = w.reshape(1, -1)
        def act(self, obs):
            if not self.q:
                o = torch.from_numpy(self.norm(obs))[None]
                x0 = torch.randn(1, self.net.h * flow.ACT_DIM, generator=self.g) + self.w
                ch = flow.sample(self.net, o, self.K, x0=x0, extra_v=self.extra_v_fn).reshape(self.net.h, flow.ACT_DIM).numpy()
                self.q = list(ch[:flow.EXEC])
            return self.q.pop(0)

    def policy(v, s):
        v = v.detach().float()
        if cfg["joint"]: z, w = v[:DZ] * rms, v[DZ:]
        else: z, w = None, v
        ex = make_extra_v_latent(lnet, z, cfg["gamma"]) if z is not None else None
        return NoisePolicy(w, net=base, norm=nrm, extra_v_fn=ex, seed=s)

    def runner(v, task, s):
        r = envs.run_episode(name, task, policy(v, s), seed=s % 100000, record=shaped)
        if shaped: p = phi(r["obs"]); return float(r["success"]), float(p[-1] - p[0])
        return float(r["success"]), float(r["rew_sum"])
    hist = []
    def evf(v, ev_tasks):
        M = []
        for j, tk in enumerate(ev_tasks):
            ep = envs.run_episode(name, tk, policy(v, 1000 + j), seed=j, record=True); O = ep["obs"]
            m = returns.ep_metrics(ep, phi); m["lifted"] = float((O[:, 6] - O[0, 6]).max() > 0.02); M.append(m)
        hist.append({k: [m[k] for m in M] for k in M[0]}); return np.array([m["success"] for m in M], float)
    dim = DZ + DW if cfg["joint"] else DW
    Ew = torch.cat([E / rms, torch.zeros(len(E), DW)], 1) if cfg["joint"] else None
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20)
    o = zlearn2.adapt_z2(pool, ev, runner, evf, dim, 0.5, 0.1, budget=max(EVAL_AT), eval_at=EVAL_AT, seed=seed, E=Ew, warm=cfg["warm"],
                         dense_round=(0.001 if shaped else 0.01))
    r = dict(cond=cond, family=name, seed=seed, shaped=shaped)
    for k, h in zip(sorted(o["eval"]), hist):
        for m in ("success", "moved", "lifted", "min_hand_obj"): r[f"{m}_n{k}"] = float(np.mean(h[m]))
    mu = o["mu"][max(EVAL_AT)]
    r.update(w_norm=round(float(mu[-DW:].norm()), 3), retrieved=(names[o["retrieval"]["best"]] if o["retrieval"] else ""), secs=round(time.time() - t0))
    return r

if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    conds = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CONDS)
    seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    od = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "n"); os.makedirs(od, exist_ok=True)
    fn = lambda c, f, s: os.path.join(od, f"{c}_{f}_s{s}.csv")
    jobs = [(c, f, s) for c in conds for s in seeds for f in F5 + FAM7 if not os.path.exists(fn(c, f, s))]
    print(f"{len(jobs)} jobs on {W} workers", flush=True)
    with ProcessPoolExecutor(W) as ex:
        futs = {ex.submit(job, c, f, s): (c, f, s) for c, f, s in jobs}
        for fu in as_completed(futs):
            c, f, s = futs[fu]
            try: r = fu.result()
            except Exception as e: print("FAIL", c, f, s, repr(e), flush=True); continue
            with open(fn(c, f, s), "w", newline="") as fh:
                w = csv.DictWriter(fh, r.keys()); w.writeheader(); w.writerow(r)
            print(f"{c:9s} {f:20s} s{s} succ " + " ".join(f"{r[f'success_n{k}']:.2f}" for k in EVAL_AT) + " | moved " + " ".join(f"{r[f'moved_n{k}']:.2f}" for k in EVAL_AT)
                  + " | lifted " + " ".join(f"{r[f'lifted_n{k}']:.2f}" for k in EVAL_AT) + f" |w| {r['w_norm']} {r['retrieved']} ({r['secs']}s)", flush=True)
