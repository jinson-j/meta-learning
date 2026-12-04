"""Post-hoc control for B1 (declared as post-hoc in exp_log): one FIXED proxy applied to every target, no selection, evaluated on the same 14 held-out instances.
The fixed proxies are the top-3 by mean 6-episode gain over the headroom targets in the E3b matrix (chosen on instances 0..5, evaluated on 6..19)."""
import sys, os, warnings, csv
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, steer
shard, nsh = int(sys.argv[1]), int(sys.argv[2])
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); net.eval(); nrm = flow.Normalizer.from_state(c["norm"])
P = torch.load(os.path.join(envs.ROOT, "cache", "proxies.pt"), weights_only=False)
ref = flow.FlowNet(hidden=128, depth=3); ref.load_state_dict(P["ref"]); ref.eval(); bank = {}
for k, sd in P["bank"].items():
    m = flow.FlowNet(hidden=128, depth=3); m.load_state_dict(sd); m.eval(); bank[k] = m
sp = envs.make_splits(); tasks = envs.load_tasks(); rows = []
FIX = ["handle-pull-v3", "plate-slide-v3", "door-close-v3"]
for target in (sp["U"] + sp["Q"])[shard::nsh]:
    ev, _ = envs.eval_and_adapt_tasks(target, tasks, 20)
    for pk in FIX:
        ex = steer.make_extra_v(bank[pk], ref, 1.0); S = []
        for j, tk in enumerate(ev[6:]):
            S.append(envs.run_episode(target, tk, flow.FlowPolicy(net, nrm, extra_v_fn=ex, seed=1006 + j), seed=6 + j, stop_after_success=0)["success"])
        rows.append(dict(target=target, proxy=pk, succ14=float(np.mean(S))))
    print(f"[{shard}] {target}", flush=True)
with open(os.path.join(envs.ROOT, "out", f"fixed_proxy_{shard}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
