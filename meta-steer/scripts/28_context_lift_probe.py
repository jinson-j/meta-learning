"""Section J: each stored context z_k x gamma on adaptation instances of FLAT-5; success / moved / lifted. usage: python scripts/28_context_lift_probe.py [workers]"""
import sys, os, warnings, csv; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MS_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
F5 = ["pick-place-v3", "pick-place-wall-v3", "shelf-place-v3", "stick-pull-v3", "stick-push-v3"]; GAMMAS = (1.0, 2.0, 4.0); _M = {}
def job(name, k, gamma):
    import numpy as np
    from msteer import envs, common, flow
    from msteer.latent import make_extra_v_latent
    if not _M:
        _M["base"], _M["nrm"], _, _ = common.load_models(); _M["lat"] = common.load_latent(os.environ.get("MS_LATENT", "")); _M["tasks"] = envs.load_tasks()
    base, nrm, tasks = _M["base"], _M["nrm"], _M["tasks"]; lnet, E, names, rms = _M["lat"]
    _, pool = envs.eval_and_adapt_tasks(name, tasks, 20); ex = make_extra_v_latent(lnet, E[k], gamma); S, Mv, L = [], [], []
    for j, tk in enumerate(pool[:10]):
        ep = envs.run_episode(name, tk, flow.FlowPolicy(base, nrm, extra_v_fn=ex, seed=5000 + j), seed=5000 + j, record=True); O = ep["obs"]
        S.append(ep["success"]); Mv.append(np.linalg.norm(O[:, 4:7] - O[0, 4:7], axis=1).max() > 0.02); L.append((O[:, 6] - O[0, 6]).max() > 0.02)
    return dict(family=name, ctx=names[k], gamma=gamma, success=float(np.mean(S)), moved=float(np.mean(Mv)), lifted=float(np.mean(L)))
if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    jobs = [(f, k, g) for f in F5 for k in range(26) for g in GAMMAS]
    with ProcessPoolExecutor(W) as ex: rows = list(ex.map(job, *zip(*jobs), chunksize=4))
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", f"j_probe{os.environ.get('MS_LATENT', '')}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    import pandas as pd; d = pd.DataFrame(rows)
    print(d.groupby(["family", "gamma"])[["success", "moved", "lifted"]].max().to_string())
    print(d.sort_values("lifted", ascending=False).groupby("family").head(3).to_string())
