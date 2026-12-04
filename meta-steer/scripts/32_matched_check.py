"""E3a-style matched check on the 26 B (training) families: each family's OWN stored context z_k, gamma 1 and 2, for the concat, FiLM run-1 and FiLM run-2
latent nets, vs the unsteered base, on the 20 evaluation instances. usage: python scripts/32_matched_check.py [workers]. Out: out/matched_check.csv"""
import sys, os, warnings, csv; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MS_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
NETS, GAMMAS = ("", "_film", "_film_s1"), (1.0, 2.0); _M = {}
def job(name, net, gamma):
    import numpy as np
    from msteer import envs, common, flow
    from msteer.latent import make_extra_v_latent
    if "base" not in _M: _M["base"], _M["nrm"], _, _ = common.load_models(); _M["tasks"] = envs.load_tasks()
    ev, _ = envs.eval_and_adapt_tasks(name, _M["tasks"], 20); ex = None
    if net is not None:
        if net not in _M: _M[net] = common.load_latent(net)
        lnet, E, names, rms = _M[net]; ex = make_extra_v_latent(lnet, E[names.index(name)], gamma)
    S = [envs.run_episode(name, tk, flow.FlowPolicy(_M["base"], _M["nrm"], extra_v_fn=ex, seed=1000 + j), seed=j, stop_after_success=0)["success"] for j, tk in enumerate(ev)]
    return dict(family=name, net="base" if net is None else (net or "concat"), gamma=gamma if net is not None else 0.0, success=float(np.mean(S)))
if __name__ == "__main__":
    import json; B = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "splits.json")))["B"]
    jobs = [(f, None, 0.0) for f in B] + [(f, n, g) for f in B for n in NETS for g in GAMMAS]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 15) as ex: rows = list(ex.map(job, *zip(*jobs)))
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "matched_check.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    import pandas as pd; d = pd.DataFrame(rows); print(d.groupby(["net", "gamma"]).success.mean().round(3).to_string())
    p = d.pivot_table(index="family", columns=["net", "gamma"], values="success"); print(p.round(2).to_string())
