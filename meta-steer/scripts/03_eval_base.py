"""E2 eval: zero-adaptation success of the frozen base policy, 20 fixed evaluation instances per family, all 45 families.
usage: python scripts/03_eval_base.py <shard> <nshards> [n_eval]   -> out/eval_base_<shard>.csv"""
import sys, os, time, warnings, csv
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs

shard, nsh = int(sys.argv[1]), int(sys.argv[2]); n_eval = int(sys.argv[3]) if len(sys.argv) > 3 else 20
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); nrm = flow.Normalizer.from_state(c["norm"])
sp = envs.make_splits(); bucket = {n: k for k, v in sp.items() for n in v}
tasks = envs.load_tasks(); names = envs.train_names()[shard::nsh]
rows = []
for name in names:
    ev, _ = envs.eval_and_adapt_tasks(name, tasks, n_eval); t0 = time.time(); S = []; R = []
    for j, tk in enumerate(ev):
        pol = flow.FlowPolicy(net, nrm, seed=1000 + j)
        r = envs.run_episode(name, tk, pol, seed=j, stop_after_success=0)
        S.append(r["success"]); R.append(r["rew_sum"])
    rows.append(dict(family=name, bucket=bucket[name], n=len(S), succ=float(np.mean(S)), rew=float(np.mean(R))))
    print(f"[{shard}] {name:28s} {bucket[name]} succ {np.mean(S):.2f} ({time.time()-t0:.0f}s)", flush=True)
with open(os.path.join(envs.ROOT, "out", f"eval_base_{shard}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
