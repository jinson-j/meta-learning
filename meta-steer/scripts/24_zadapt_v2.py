"""Section G: inner-loop variants on the 7 retrieval-reachable families, 3 seeds, parallel. usage: python scripts/24_zadapt_v2.py [workers] [conds,comma] [seeds,comma] [tag]
One CSV per (cond, family, seed) in out/g/ (skipped if present: resumable). Latent net: latent{tag}.pt (default 256)."""
import sys, os, time, warnings, csv, json; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MS_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed

FAM7 = ["drawer-open-v3", "drawer-close-v3", "button-press-v3", "dial-turn-v3", "coffee-pull-v3", "sweep-v3", "sweep-into-v3"]
# cond -> (gamma, warm, snes, shuffle[, extra kwargs for adapt_z2[, families]])
CONDS = {"es": (1.0, False, False, False), "es_shuf": (1.0, False, False, True), "warm": (1.0, True, False, False), "snes": (1.0, False, True, False),
         "warm_snes": (1.0, True, True, False), "warm_snes_shuf": (1.0, True, True, True), "es_g2": (2.0, False, False, False),
         # G2 (declared after G):
         "warm_g2": (2.0, True, False, False), "snes_fix": (1.0, False, True, False, dict(lr_sigma=3.2)),
         "es_sonly": (1.0, False, False, False, dict(dense_round=1e12), ["button-press-v3"]), "warm_sonly": (1.0, True, False, False, dict(dense_round=1e12), ["button-press-v3"]),
         # G3:
         "warm_g2_sonly": (2.0, True, False, False, dict(dense_round=1e12)), "warm_g2_mix": (2.0, True, False, False, dict(dense_weight=0.25)),
         # G4:
         "warm_g2_shuf": (2.0, True, False, True), "warm_g3": (3.0, True, False, False)}
EVAL_AT = (0, 64, 128, 256, 512)
_M = {}

def job(cond, name, seed, tag):
    import numpy as np, torch
    from msteer import envs, common, zlearn, zlearn2
    if not _M:
        _M["base"], _M["nrm"], _, _ = common.load_models(); _M["lat"] = common.load_latent(tag); _M["tasks"] = envs.load_tasks()
    base, nrm, tasks = _M["base"], _M["nrm"], _M["tasks"]; lnet, E, names, rms = _M["lat"]
    gamma, warm, snes, shuf = CONDS[cond][:4]; kw = CONDS[cond][4] if len(CONDS[cond]) > 4 else {}; t0 = time.time()
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20)
    o = zlearn2.adapt_z2(pool, ev, zlearn.sim_runner(name, base, nrm, lnet, gamma), zlearn.sim_eval(name, base, nrm, lnet, gamma), lnet.dz, 0.5 * rms, 0.1 * rms,
                         budget=max(EVAL_AT), eval_at=EVAL_AT, shuffle=shuf, seed=seed, E=E, warm=warm, snes=snes, **kw)
    r = dict(tag=tag or "256", cond=cond, family=name, seed=seed, **{f"s_n{k}": float(o["eval"][k].mean()) for k in EVAL_AT if k in o["eval"]},
             sig=json.dumps({k: round(v, 3) for k, v in o["sig"].items()}), mu_norm=json.dumps({k: round(float(v.norm()), 2) for k, v in o["mu"].items()}),
             retrieved=(names[o["retrieval"]["best"]] if o["retrieval"] else ""), grp_succ=json.dumps([round(x, 3) for x in o["grp_succ"]]), secs=round(time.time() - t0))
    return r

if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    conds = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CONDS)
    seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    od = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "g"); os.makedirs(od, exist_ok=True)
    fn = lambda c, f, s: os.path.join(od, f"{c}{tag}_{f}_s{s}.csv")
    jobs = [(c, f, s) for s in seeds for c in conds for f in (CONDS[c][5] if len(CONDS[c]) > 5 else FAM7) if not os.path.exists(fn(c, f, s))]
    print(f"{len(jobs)} jobs on {W} workers", flush=True)
    with ProcessPoolExecutor(W) as ex:
        futs = {ex.submit(job, c, f, s, tag): (c, f, s) for c, f, s in jobs}
        for fu in as_completed(futs):
            c, f, s = futs[fu]
            try: r = fu.result()
            except Exception as e: print("FAIL", c, f, s, repr(e), flush=True); continue
            with open(fn(c, f, s), "w", newline="") as fh:
                w = csv.DictWriter(fh, r.keys()); w.writeheader(); w.writerow(r)
            print(f"{c:15s} {f:16s} s{s} " + " ".join(f"n{k} {r.get(f's_n{k}', float('nan')):.2f}" for k in EVAL_AT) + f" {r['retrieved']} ({r['secs']}s)", flush=True)
