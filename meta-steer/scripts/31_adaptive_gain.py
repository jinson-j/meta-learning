"""Section R: the guidance gain gamma is adapted by the inner loop instead of hand-picked. Searched vector v (whitened, dim dz + 1):
z = rms * v[:dz], gamma = clamp(2 * exp(S_G * v[dz]), 0.5, 8). Retrieval warm start on z (gamma = 2 during retrieval); same ES as section G.
Arms: ag_fam7 (concat net, env key, FAM7; compare warm_g2 .748), ag_flat (FiLM run-1 net, lift-first key, FLAT-5; compare ms_g4 FiLM).
usage: python scripts/31_adaptive_gain.py [workers] [conds] [seeds]. Out: out/r/."""
import sys, os, time, warnings, csv, json; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MS_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed

FAM7 = ["drawer-open-v3", "drawer-close-v3", "button-press-v3", "dial-turn-v3", "coffee-pull-v3", "sweep-v3", "sweep-into-v3"]
F5 = ["pick-place-v3", "pick-place-wall-v3", "shelf-place-v3", "stick-pull-v3", "stick-push-v3"]
CONDS = {"ag_fam7": dict(lat="", fams=FAM7, flat=False), "ag_flat": dict(lat="_film", fams=F5, flat=True)}
EVAL_AT = (0, 64, 128, 256, 512); S_G = 0.5; G0 = 2.0
_M = {}

def job(cond, name, seed):
    import numpy as np, torch
    from msteer import envs, common, flow, zlearn2, returns
    from msteer.latent import make_extra_v_latent
    cfg = CONDS[cond]
    if cfg["lat"] not in _M:
        _M[cfg["lat"]] = common.load_latent(cfg["lat"])
    if "base" not in _M:
        _M["base"], _M["nrm"], _, _ = common.load_models(); _M["tasks"] = envs.load_tasks()
    base, nrm, tasks = _M["base"], _M["nrm"], _M["tasks"]; lnet, E, names, rms = _M[cfg["lat"]]; phi = returns.phi_slots; DZ = lnet.dz; t0 = time.time()
    gam = lambda v: float(np.clip(G0 * np.exp(S_G * float(v[DZ])), 0.5, 8.0))
    lift = lambda O: float(max(0.0, (O[:, 6] - O[0, 6]).max()))
    def pol(v, s):
        v = v.detach().float(); return flow.FlowPolicy(base, nrm, extra_v_fn=make_extra_v_latent(lnet, v[:DZ] * rms, gam(v)), seed=s)
    def runner(v, task, s):
        r = envs.run_episode(name, task, pol(v, s), seed=s % 100000, record=cfg["flat"])
        if not cfg["flat"]: return float(r["success"]), float(r["rew_sum"])
        p = phi(r["obs"]); return float(r["success"]), float(p[-1] - p[0]) + 100.0 * np.floor(min(lift(r["obs"]), 0.10) / 0.02)
    hist = []
    def evf(v, ev_tasks):
        M = []
        for j, tk in enumerate(ev_tasks):
            ep = envs.run_episode(name, tk, pol(v, 1000 + j), seed=j, record=True); m = returns.ep_metrics(ep, phi); m["lifted"] = float(lift(ep["obs"]) > 0.02); M.append(m)
        hist.append({k: [m[k] for m in M] for k in M[0]}); return np.array([m["success"] for m in M], float)
    Ew = torch.cat([E / rms, torch.zeros(len(E), 1)], 1)
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20)
    o = zlearn2.adapt_z2(pool, ev, runner, evf, DZ + 1, 0.5, 0.1, budget=max(EVAL_AT), eval_at=EVAL_AT, seed=seed, E=Ew, warm=True, dense_round=(0.001 if cfg["flat"] else 0.01))
    r = dict(cond=cond, family=name, seed=seed)
    for k, h in zip(sorted(o["eval"]), hist):
        for m in ("success", "moved", "lifted"): r[f"{m}_n{k}"] = float(np.mean(h[m]))
    for k in sorted(o["mu"]): r[f"gamma_n{k}"] = round(gam(o["mu"][k]), 3)
    r.update(retrieved=names[o["retrieval"]["best"]], secs=round(time.time() - t0)); return r

if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    conds = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CONDS)
    seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    od = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "r"); os.makedirs(od, exist_ok=True)
    fn = lambda c, f, s: os.path.join(od, f"{c}_{f}_s{s}.csv")
    jobs = [(c, f, s) for c in conds for s in seeds for f in CONDS[c]["fams"] if not os.path.exists(fn(c, f, s))]
    print(f"{len(jobs)} jobs on {W} workers", flush=True)
    with ProcessPoolExecutor(W) as ex:
        futs = {ex.submit(job, c, f, s): (c, f, s) for c, f, s in jobs}
        for fu in as_completed(futs):
            c, f, s = futs[fu]
            try: r = fu.result()
            except Exception as e: print("FAIL", c, f, s, repr(e), flush=True); continue
            with open(fn(c, f, s), "w", newline="") as fh:
                w = csv.DictWriter(fh, r.keys()); w.writeheader(); w.writerow(r)
            print(f"{c:8s} {f:20s} s{s} succ " + " ".join(f"{r[f'success_n{k}']:.2f}" for k in EVAL_AT) + " | lifted " + " ".join(f"{r[f'lifted_n{k}']:.2f}" for k in EVAL_AT)
                  + " | gamma " + " ".join(f"{r.get(f'gamma_n{k}', float('nan')):.2f}" for k in EVAL_AT[1:]) + f" {r['retrieved']} ({r['secs']}s)", flush=True)
