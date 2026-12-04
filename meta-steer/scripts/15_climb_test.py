"""D2: can the inner learner climb a trivially climbable return? reach-v3, Phi'(s) = -|hand - (goal + (0,0,0.10))|. usage: python scripts/15_climb_test.py <shard> <nshards> [config]"""
import sys, os, time, warnings, csv, json; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, inner, common, returns
shard, nsh = int(sys.argv[1]), int(sys.argv[2]); cfg = sys.argv[3] if len(sys.argv) > 3 else "base"
CFG = dict(base=dict(weighting="relu", buffer=True, lr=3e-4, steps=150), awr=dict(weighting="awr", buffer=True, lr=3e-4, steps=150),
           single=dict(weighting="relu", buffer=False, lr=3e-4, steps=150), lr1e3=dict(weighting="relu", buffer=True, lr=1e-3, steps=150))[cfg]
net, nrm, ref, bank = common.load_models(); tasks = envs.load_tasks(); name = "reach-v3"
phi = returns.phi_shifted_goal((0, 0, 0.10))
variants = dict(a=returns.telescoped(phi), b=lambda ep: float(phi(ep["obs"])[-1]))
ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20)
if shard == 0 and cfg == "base":   # instance-noise diagnostic under the unsteered base
    s0, sT = [], []
    for j, tk in enumerate(pool[:16]):
        e = envs.run_episode(name, tk, flow.FlowPolicy(net, nrm, seed=j), seed=j, record=True); p = phi(e["obs"]); s0.append(p[0]); sT.append(p[-1])
    s0, sT = np.array(s0), np.array(sT); print(f"DIAG unsteered base on 16 adaptation instances: std Phi'(s0)={s0.std():.4f}  std Phi'(sT)={sT.std():.4f}  std(sT-s0)={(sT-s0).std():.4f}  mean final dist={-sT.mean():.4f}", flush=True)
TRUE_ONLY = os.environ.get("CLIMB_TRUE_ONLY") == "1"   # fallback configs: only the true runs (a failing true run cannot pass the declared rule anyway)
jobs = [(v, ctl, sd) for sd in (0, 1) for v in ("a", "b") for ctl in (("true",) if TRUE_ONLY else ("true", "shuffled"))][shard::nsh]; rows = []
for v, ctl, sd in jobs:
    t0 = time.time()
    ef = lambda tn, evs: inner.evaluate_metrics(name, evs, net, nrm, tn, ref, 1.0, phi=phi)
    o = inner.adapt(name, tasks, net, nrm, ref, 1.0, CFG["lr"], CFG["steps"], G=8, rounds=16, eval_after=(0, 4, 8, 16), n_eval=20, shuffle=(ctl == "shuffled"), seed=sd,
                    weighting=CFG["weighting"], buffer=CFG["buffer"], return_fn=variants[v], eval_fn=ef, phi=phi)
    r = dict(cfg=cfg, variant=v, control=ctl, seed=sd, **{f"dist_n{8*k}": -o["eval"][k]["phi_final"] for k in (0, 4, 8, 16)}, **{f"succ_n{8*k}": o["eval"][k]["success"] for k in (0, 4, 8, 16)},
             grp_phi_final=json.dumps([round(m["phi_final"], 4) for m in o["grp_metrics"]]))
    rows.append(r); print(f"[{shard}] {cfg} variant {v} {ctl:8s} seed {sd}: final dist to P' n0 {r['dist_n0']:.3f} n32 {r['dist_n32']:.3f} n64 {r['dist_n64']:.3f} n128 {r['dist_n128']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(envs.ROOT, "out", f"climb_{cfg}_{shard}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
