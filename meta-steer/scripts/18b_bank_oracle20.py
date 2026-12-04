"""E3(b) reference computed on the SAME 20 evaluation instances as the latent sweep: old bank, each of the 26 task proxies (g=1) on the 7 retrieval-reachable families. usage: python scripts/18b_bank_oracle20.py <shard> <nshards>"""
import sys, os, time, warnings, csv; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, common, steer
shard, nsh = int(sys.argv[1]), int(sys.argv[2]); base, nrm, ref, bank = common.load_models(); tasks = envs.load_tasks(); rows = []
FAM7 = ["drawer-open-v3", "drawer-close-v3", "button-press-v3", "dial-turn-v3", "coffee-pull-v3", "sweep-v3", "sweep-into-v3"]
def succ(name, evt, ex):
    return float(np.mean([envs.run_episode(name, tk, flow.FlowPolicy(base, nrm, extra_v_fn=ex, seed=1000 + j), seed=j, stop_after_success=0)["success"] for j, tk in enumerate(evt)]))
for name in FAM7[shard::nsh]:
    t0 = time.time(); ev, _ = envs.eval_and_adapt_tasks(name, tasks, 20); b = succ(name, ev, None)
    S = {k: succ(name, ev, steer.make_extra_v(m, ref, 1.0)) for k, m in bank.items()}; top = max(S, key=S.get)
    for k, v in S.items(): rows.append(dict(family=name, proxy=k, base=b, steered=v))
    print(f"[{shard}] bank {name:18s} base {b:.2f} best proxy {top} {S[top]:.2f} (gain {S[top]-b:+.2f}) ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(envs.ROOT, "out", f"bank_oracle20_{shard}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
