"""Section H: the section-G recipe (retrieval warm start + gamma 2) on the potential-validated families with the FIXED potential as the return
(key = (success, Phi(s_T) - Phi(s_0)), as phase 2). usage: python scripts/26_shaped_v2.py [workers] [conds] [seeds]. One CSV per job in out/h/."""
import sys, os, time, warnings, csv, json; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MS_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed

FAMS = ["pick-place-v3", "pick-place-wall-v3", "shelf-place-v3", "stick-pull-v3", "stick-push-v3", "pick-out-of-hole-v3", "coffee-push-v3",
        "coffee-pull-v3", "sweep-v3", "sweep-into-v3"]
CONDS = {"es": (1.0, False, False), "warm_g2": (2.0, True, False), "warm_g2_shuf": (2.0, True, True)}   # gamma, warm, shuffle
EVAL_AT = (0, 64, 128, 256, 512)
_M = {}

def job(cond, name, seed):
    import numpy as np
    from msteer import envs, common, zlearn, zlearn2, returns
    if not _M:
        _M["base"], _M["nrm"], _, _ = common.load_models(); _M["lat"] = common.load_latent(""); _M["tasks"] = envs.load_tasks()
    base, nrm, tasks = _M["base"], _M["nrm"], _M["tasks"]; lnet, E, names, rms = _M["lat"]; phi = returns.phi_slots
    gamma, warm, shuf = CONDS[cond]; t0 = time.time()
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20); evf, hist = zlearn.sim_eval_metrics(name, base, nrm, lnet, gamma, phi)
    o = zlearn2.adapt_z2(pool, ev, zlearn.sim_runner_phi(name, base, nrm, lnet, gamma, phi), evf, lnet.dz, 0.5 * rms, 0.1 * rms,
                         budget=max(EVAL_AT), eval_at=EVAL_AT, shuffle=shuf, seed=seed, E=E, warm=warm, dense_round=0.001)
    ks = sorted(o["eval"]); r = dict(cond=cond, family=name, seed=seed)
    for k, h in zip(ks, hist):
        r[f"s_n{k}"] = float(np.mean(h["success"])); r[f"moved_n{k}"] = float(np.mean(h["moved"])); r[f"minho_n{k}"] = float(np.mean(h["min_hand_obj"]))
    r.update(retrieved=(names[o["retrieval"]["best"]] if o["retrieval"] else ""), grp_succ=json.dumps([round(x, 3) for x in o["grp_succ"]]), secs=round(time.time() - t0))
    return r

if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    conds = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CONDS)
    seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    od = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "h"); os.makedirs(od, exist_ok=True)
    fn = lambda c, f, s: os.path.join(od, f"{c}_{f}_s{s}.csv")
    jobs = [(c, f, s) for s in seeds for c in conds for f in FAMS if not os.path.exists(fn(c, f, s))]
    print(f"{len(jobs)} jobs on {W} workers", flush=True)
    with ProcessPoolExecutor(W) as ex:
        futs = {ex.submit(job, c, f, s): (c, f, s) for c, f, s in jobs}
        for fu in as_completed(futs):
            c, f, s = futs[fu]
            try: r = fu.result()
            except Exception as e: print("FAIL", c, f, s, repr(e), flush=True); continue
            with open(fn(c, f, s), "w", newline="") as fh:
                w = csv.DictWriter(fh, r.keys()); w.writeheader(); w.writerow(r)
            print(f"{c:13s} {f:20s} s{s} succ " + " ".join(f"{r.get(f's_n{k}', float('nan')):.2f}" for k in EVAL_AT) + " | moved " + " ".join(f"{r.get(f'moved_n{k}', float('nan')):.2f}" for k in EVAL_AT) + f" {r['retrieved']} ({r['secs']}s)", flush=True)
