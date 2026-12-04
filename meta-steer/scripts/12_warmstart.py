"""C2: warm-start (bandit-retrieved proxy) + inner loop vs retrieval alone. usage: python scripts/12_warmstart.py <shard> <nshards>"""
import sys, os, time, warnings, csv
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, pandas as pd
from msteer import flow, envs, inner
shard, nsh = int(sys.argv[1]), int(sys.argv[2])
FAMS = ["drawer-close-v3", "dial-turn-v3", "coffee-pull-v3", "sweep-v3", "sweep-into-v3"]
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); net.eval(); nrm = flow.Normalizer.from_state(c["norm"])
P = torch.load(os.path.join(envs.ROOT, "cache", "proxies.pt"), weights_only=False)
ref = flow.FlowNet(hidden=128, depth=3); ref.load_state_dict(P["ref"]); ref.eval(); bank = {}
for k, sd in P["bank"].items():
    m = flow.FlowNet(hidden=128, depth=3); m.load_state_dict(sd); m.eval(); bank[k] = m
for p in list(net.parameters()) + list(ref.parameters()) + [q for m in bank.values() for q in m.parameters()]: p.requires_grad_(False)
tasks = envs.load_tasks(); B = pd.read_csv(os.path.join(envs.ROOT, "out", "bandit_all.csv")); B["target"] = B.target.str.replace("-v3", "")
sel = B[(B.B == 32) & (B.scorer == "succ_dense")]
jobs = [(f, rep, sh) for sh in (False, True) for rep in range(3) for f in FAMS][shard::nsh]; rows = []
for name, rep, shuf in jobs:
    t0 = time.time(); pick = sel[(sel.target == name.replace("-v3", "")) & (sel.rep == rep)].picked.iloc[0]
    init = ref if pick == "none" else bank[pick]
    o = inner.adapt(name, tasks, net, nrm, ref, 1.0, 3e-4, 150, G=8, rounds=8, eval_after=(0, 2, 4, 8), n_eval=20, shuffle=shuf, seed=rep, weighting="relu", buffer=True, init_net=init)
    rows.append(dict(family=name, rep=rep, pick=pick, control="shuffled" if shuf else "true", start=o["eval"][0], n16=o["eval"][2], n32=o["eval"][4], n64=o["eval"][8]))
    print(f"[{shard}] {name:16s} rep{rep} {rows[-1]['control']:8s} pick {pick:20s} start {o['eval'][0]:.2f} n16 {o['eval'][2]:.2f} n32 {o['eval'][4]:.2f} n64 {o['eval'][8]:.2f} ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(envs.ROOT, "out", f"warmstart_{shard}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
