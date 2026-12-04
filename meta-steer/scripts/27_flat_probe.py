"""Section I: why do the FLAT-5 families move the object but never succeed under warm start + gamma 2? Budget vs potential.
Arms: long = warm_g2 with the phase-2 return to n=2048; lift = warm_g2 to n=512 with return dPhi + W_LIFT * max_t (obj1_z(t) - obj1_z(0))^+.
usage: python scripts/27_flat_probe.py [workers] [conds] [seeds]. One CSV per job in out/i/."""
import sys, os, time, warnings, csv, json; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MS_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed

F5 = ["pick-place-v3", "pick-place-wall-v3", "shelf-place-v3", "stick-pull-v3", "stick-push-v3"]
W_LIFT = 2.0
CONDS = {"long": dict(lift=False, eval_at=(0, 64, 128, 256, 512, 1024, 2048)), "lift": dict(lift=True, eval_at=(0, 64, 128, 256, 512)),
         # section L (gamma 4):
         "g4": dict(lift=False, eval_at=(0, 64, 128, 256, 512), gamma=4.0), "g4_lift": dict(lift=True, eval_at=(0, 64, 128, 256, 512), gamma=4.0),
         # section M (milestone-lexicographic key: success > lift level in 2 cm steps up to 10 cm > dPhi):
         "ms_g2": dict(lift="lex", eval_at=(0, 64, 128, 256, 512), gamma=2.0), "ms_g4": dict(lift="lex", eval_at=(0, 64, 128, 256, 512), gamma=4.0),
         "ms_g4_shuf": dict(lift="lex", eval_at=(0, 64, 128, 256, 512), gamma=4.0, shuffle=True),
         # section P (FiLM latent): gamma 2 at 512 with the phase-2 return
         "g2": dict(lift=False, eval_at=(0, 64, 128, 256, 512), gamma=2.0)}
_M = {}

def job(cond, name, seed):
    import numpy as np
    from msteer import envs, common, flow, zlearn2, returns
    from msteer.latent import make_extra_v_latent
    if not _M:
        _M["base"], _M["nrm"], _, _ = common.load_models(); _M["lat"] = common.load_latent(os.environ.get("MS_LATENT", "")); _M["tasks"] = envs.load_tasks()
    base, nrm, tasks = _M["base"], _M["nrm"], _M["tasks"]; lnet, E, names, rms = _M["lat"]; phi = returns.phi_slots
    cfg = CONDS[cond]; GAMMA = cfg.get("gamma", 2.0); t0 = time.time()
    lift = lambda O: float(max(0.0, (O[:, 6] - O[0, 6]).max()))
    def runner(z, task, s):
        r = envs.run_episode(name, task, flow.FlowPolicy(base, nrm, extra_v_fn=make_extra_v_latent(lnet, z, GAMMA), seed=s), seed=s % 100000, record=True)
        p = phi(r["obs"]); ret = float(p[-1] - p[0])
        if cfg["lift"] == "lex": ret += 100.0 * np.floor(min(lift(r["obs"]), 0.10) / 0.02)   # lift level dominates dPhi (|dPhi| < 2)
        elif cfg["lift"]: ret += W_LIFT * lift(r["obs"])
        return float(r["success"]), ret
    hist = []
    def evf(z, ev_tasks):
        ex = make_extra_v_latent(lnet, z, GAMMA); M = []
        for j, tk in enumerate(ev_tasks):
            ep = envs.run_episode(name, tk, flow.FlowPolicy(base, nrm, extra_v_fn=ex, seed=1000 + j), seed=j, record=True)
            m = returns.ep_metrics(ep, phi); m["lifted"] = float(lift(ep["obs"]) > 0.02); M.append(m)
        hist.append({k: [m[k] for m in M] for k in M[0]}); return np.array([m["success"] for m in M], float)
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20)
    o = zlearn2.adapt_z2(pool, ev, runner, evf, lnet.dz, 0.5 * rms, 0.1 * rms, budget=max(cfg["eval_at"]), eval_at=cfg["eval_at"], seed=seed, E=E, warm=True, dense_round=0.001, shuffle=cfg.get("shuffle", False))
    r = dict(cond=cond, family=name, seed=seed)
    for k, h in zip(sorted(o["eval"]), hist):
        for m in ("success", "moved", "lifted", "min_hand_obj"): r[f"{m}_n{k}"] = float(np.mean(h[m]))
    r.update(retrieved=names[o["retrieval"]["best"]], grp_succ=json.dumps([round(x, 3) for x in o["grp_succ"]]), secs=round(time.time() - t0))
    return r

if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    conds = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CONDS)
    seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    od = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "i" + os.environ.get("MS_LATENT", "")); os.makedirs(od, exist_ok=True)
    fn = lambda c, f, s: os.path.join(od, f"{c}_{f}_s{s}.csv")
    jobs = [(c, f, s) for c in conds for s in seeds for f in F5 if not os.path.exists(fn(c, f, s))]   # long jobs first
    print(f"{len(jobs)} jobs on {W} workers", flush=True)
    with ProcessPoolExecutor(W) as ex:
        futs = {ex.submit(job, c, f, s): (c, f, s) for c, f, s in jobs}
        for fu in as_completed(futs):
            c, f, s = futs[fu]
            try: r = fu.result()
            except Exception as e: print("FAIL", c, f, s, repr(e), flush=True); continue
            with open(fn(c, f, s), "w", newline="") as fh:
                w = csv.DictWriter(fh, r.keys()); w.writeheader(); w.writerow(r)
            ks = CONDS[c]["eval_at"]
            print(f"{c:5s} {f:20s} s{s} succ " + " ".join(f"{r[f'success_n{k}']:.2f}" for k in ks) + " | moved " + " ".join(f"{r[f'moved_n{k}']:.2f}" for k in ks)
                  + " | lifted " + " ".join(f"{r[f'lifted_n{k}']:.2f}" for k in ks) + f" {r['retrieved']} ({r['secs']}s)", flush=True)
