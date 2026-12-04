"""D2c: climb test with exploration noise in rollouts (act_noise), evaluation noise-free. usage: python scripts/15b_climb_noise.py <shard> <nshards> [controls: true|both]"""
import sys, os, time, warnings, csv, json; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, inner, common, returns
shard, nsh = int(sys.argv[1]), int(sys.argv[2]); ctls = ("true",) if (len(sys.argv) < 4 or sys.argv[3] == "true") else ("true", "shuffled")
MODE = os.environ.get("CLIMB_MODE", "noise"); VARS = os.environ.get("CLIMB_VARIANTS", "b,a").split(",")   # noise: iid per-element (D2c); bias: one offset per episode (D2d)
SIG = [float(x) for x in os.environ.get("CLIMB_SIGMAS", "0.1,0.2,0.4").split(",")]
net, nrm, ref, bank = common.load_models(); tasks = envs.load_tasks(); name = "reach-v3"; phi = returns.phi_shifted_goal((0, 0, 0.10))
variants = dict(a=returns.telescoped(phi), b=lambda ep: float(phi(ep["obs"])[-1]))
jobs = [(s, v, ctl) for s in SIG for v in VARS for ctl in ctls][shard::nsh]; rows = []
for s, v, ctl in jobs:
    t0 = time.time(); ef = lambda tn, evs: inner.evaluate_metrics(name, evs, net, nrm, tn, ref, 1.0, phi=phi)
    o = inner.adapt(name, tasks, net, nrm, ref, 1.0, 3e-4, 150, G=8, rounds=16, eval_after=(0, 4, 8, 16), n_eval=20, shuffle=(ctl == "shuffled"), seed=0,
                    weighting="relu", buffer=True, return_fn=variants[v], eval_fn=ef, phi=phi, act_noise=(s if MODE == 'noise' else 0.0), episode_bias=(s if MODE == 'bias' else 0.0))
    r = dict(mode=MODE, sigma=s, variant=v, control=ctl, seed=0, **{f"dist_n{8*k}": -o["eval"][k]["phi_final"] for k in (0, 4, 8, 16)}, grp_phi_final=json.dumps([round(m["phi_final"], 4) for m in o["grp_metrics"]]))
    rows.append(r); print(f"[{shard}] {MODE} sigma {s} variant {v} {ctl:8s}: final dist n0 {r['dist_n0']:.3f} n32 {r['dist_n32']:.3f} n64 {r['dist_n64']:.3f} n128 {r['dist_n128']:.3f} | train-time group final dist per round {[round(-m['phi_final'],3) for m in o['grp_metrics']][::3]} ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(envs.ROOT, "out", f"climb{MODE}_{shard}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
