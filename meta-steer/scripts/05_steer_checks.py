"""E3 checks. mode 'matched': each B family steered with its own task proxy (g=0.4 and 1.0), 20 eval instances, paired with the base run (same noise seeds).
mode 'transfer': every B task proxy applied to each U/Q family (g=1.0), first 6 eval instances, plus the no-steer base on the same 6 (paired).
usage: python scripts/05_steer_checks.py <mode> <shard> <nshards>"""
import sys, os, time, warnings, csv
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, steer

mode, shard, nsh = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); nrm = flow.Normalizer.from_state(c["norm"])
P = torch.load(os.path.join(envs.ROOT, "cache", "proxies.pt"), weights_only=False)
ref = flow.FlowNet(hidden=128, depth=3); ref.load_state_dict(P["ref"])
bank = {}
for k, sd in P["bank"].items():
    m = flow.FlowNet(hidden=128, depth=3); m.load_state_dict(sd); bank[k] = m
sp = envs.make_splits(); tasks = envs.load_tasks()

def run(name, evtasks, task_net, gamma):
    ex = steer.make_extra_v(task_net, ref, gamma); S = []
    for j, tk in enumerate(evtasks):
        pol = flow.FlowPolicy(net, nrm, extra_v_fn=ex, seed=1000 + j)
        S.append(envs.run_episode(name, tk, pol, seed=j, stop_after_success=0)["success"])
    return float(np.mean(S)), len(S)

rows = []
if mode == "matched":
    for name in sp["B"][shard::nsh]:
        ev, _ = envs.eval_and_adapt_tasks(name, tasks, 20); t0 = time.time()
        for g in (0.4, 1.0):
            s, n = run(name, ev, bank[name], g); rows.append(dict(family=name, gamma=g, n=n, succ=s))
        print(f"[{shard}] {name:26s} g0.4 {rows[-2]['succ']:.2f}  g1.0 {rows[-1]['succ']:.2f}  ({time.time()-t0:.0f}s)", flush=True)
else:
    targets = (sp["U"] + sp["Q"])[shard::nsh]
    for name in targets:
        ev, _ = envs.eval_and_adapt_tasks(name, tasks, 20); ev = ev[:6]; t0 = time.time()
        s, n = run(name, ev, None, 0.0); rows.append(dict(target=name, proxy="none", n=n, succ=s))
        for pk in sp["B"]:
            s, n = run(name, ev, bank[pk], 1.0); rows.append(dict(target=name, proxy=pk, n=n, succ=s))
        best = max(rows[-len(sp["B"]):], key=lambda r: r["succ"])
        print(f"[{shard}] {name:26s} base {rows[-len(sp['B'])-1]['succ']:.2f}  best proxy {best['proxy']} {best['succ']:.2f} ({time.time()-t0:.0f}s)", flush=True)
with open(os.path.join(envs.ROOT, "out", f"steer_{mode}_{shard}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
