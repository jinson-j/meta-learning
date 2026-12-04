"""C1: premise test, 512 adaptation episodes on the 8 families retrieval cannot reach. usage: python scripts/11_premise_rl.py <shard> <nshards>"""
import sys, os, time, warnings, csv
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, inner
shard, nsh = int(sys.argv[1]), int(sys.argv[2])
FAMS = ["pick-place-v3", "pick-place-wall-v3", "shelf-place-v3", "stick-pull-v3", "stick-push-v3", "lever-pull-v3", "pick-out-of-hole-v3", "coffee-push-v3"]
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); net.eval(); nrm = flow.Normalizer.from_state(c["norm"])
P = torch.load(os.path.join(envs.ROOT, "cache", "proxies.pt"), weights_only=False)
ref = flow.FlowNet(hidden=128, depth=3); ref.load_state_dict(P["ref"]); ref.eval()
for p in list(net.parameters()) + list(ref.parameters()): p.requires_grad_(False)
tasks = envs.load_tasks()
jobs = [(f, sh) for sh in (False, True) for f in FAMS][shard::nsh]       # true runs first
for name, shuf in jobs:
    ctrl = "shuffled" if shuf else "true"; path = os.path.join(envs.ROOT, "out", f"premise_{name.replace('-v3','')}_{ctrl}.csv")
    if os.path.exists(path): continue
    t0 = time.time(); ev, _ = envs.eval_and_adapt_tasks(name, tasks, 20); base20 = inner.evaluate(name, ev, net, nrm, None, ref, 0.0)
    o = inner.adapt(name, tasks, net, nrm, ref, 1.0, 3e-4, 150, G=8, rounds=64, eval_after=(4, 8, 16, 32, 64), n_eval=20, shuffle=shuf, seed=0, weighting="relu", buffer=True)
    row = dict(family=name, control=ctrl, base20=base20, **{f"n{8*k}": o["eval"][k] for k in (4, 8, 16, 32, 64)},
               grp_succ=";".join(f"{x:.3f}" for x in o["grp_succ"]), grp_ret=";".join(f"{x:.1f}" for x in o["grp_ret"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, row.keys()); w.writeheader(); w.writerow(row)
    r = np.array(o["grp_ret"])
    print(f"[{shard}] {name:22s} {ctrl:8s} base {base20:.2f} n32 {o['eval'][4]:.2f} n64 {o['eval'][8]:.2f} n128 {o['eval'][16]:.2f} n256 {o['eval'][32]:.2f} n512 {o['eval'][64]:.2f} | ret r1-8 {r[:8].mean():.0f} r57-64 {r[-8:].mean():.0f} ({time.time()-t0:.0f}s)", flush=True)
