"""A3: update-rule grid on 5 covered families (positive control). usage: python scripts/08_update_grid.py <shard> <nshards> <seeds comma sep>"""
import sys, os, time, warnings, csv, itertools
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, inner

shard, nsh = int(sys.argv[1]), int(sys.argv[2]); seeds = [int(x) for x in sys.argv[3].split(",")]
FAMS = ["soccer-v3", "push-back-v3", "handle-pull-side-v3", "handle-pull-v3", "peg-unplug-side-v3"]
BASE20 = dict(soccer=0.45, **{"push-back": 0.60, "handle-pull-side": 0.60, "handle-pull": 0.75, "peg-unplug-side": 0.75})
CFGS = [dict(weighting=w, buffer=b, steps=s) for w in ("relu", "awr") for b in (False, True) for s in (50, 150)]
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); net.eval(); nrm = flow.Normalizer.from_state(c["norm"])
P = torch.load(os.path.join(envs.ROOT, "cache", "proxies.pt"), weights_only=False)
ref = flow.FlowNet(hidden=128, depth=3); ref.load_state_dict(P["ref"]); ref.eval()
for p in list(net.parameters()) + list(ref.parameters()): p.requires_grad_(False)
tasks = envs.load_tasks()
jobs = [(ci, sd) for sd in seeds for ci in range(len(CFGS))][shard::nsh]
for ci, sd in jobs:
    path = os.path.join(envs.ROOT, "out", f"grid_c{ci}_s{sd}.csv")
    if os.path.exists(path): continue
    cfg = CFGS[ci]; rows = []; t0 = time.time()
    for name in FAMS:
        for shuf in (False, True):
            o = inner.adapt(name, tasks, net, nrm, ref, 1.0, 3e-4, cfg["steps"], G=8, rounds=4, eval_after=(2, 4), n_eval=20, shuffle=shuf, seed=sd,
                            weighting=cfg["weighting"], buffer=cfg["buffer"])
            rows.append(dict(cfg=ci, weighting=cfg["weighting"], buffer=cfg["buffer"], steps=cfg["steps"], seed=sd, family=name,
                             control="shuffled" if shuf else "true", base20=BASE20[name.replace("-v3", "")], n16=o["eval"][2], n32=o["eval"][4]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    t = [r for r in rows if r["control"] == "true"]; s_ = [r for r in rows if r["control"] == "shuffled"]
    print(f"[{shard}] cfg{ci} {cfg} seed {sd}: n16 true-base {np.mean([r['n16']-r['base20'] for r in t]):+.3f} shuf-base {np.mean([r['n16']-r['base20'] for r in s_]):+.3f} ({time.time()-t0:.0f}s)", flush=True)
