"""E3b: remove the selection bias of 'best of 26 proxies on 6 episodes'. For each U/Q target: pick the proxy with the highest 6-episode success
(random tie-break, fixed seed), then evaluate that proxy and the unsteered base on the OTHER 14 evaluation instances (6..19). Also: uniform mixture of all 26 proxies (no selection) on all 20.
usage: python scripts/06_transfer_holdout.py <shard> <nshards>"""
import sys, os, warnings, csv
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, pandas as pd
from msteer import flow, envs, steer

shard, nsh = int(sys.argv[1]), int(sys.argv[2])
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); nrm = flow.Normalizer.from_state(c["norm"])
P = torch.load(os.path.join(envs.ROOT, "cache", "proxies.pt"), weights_only=False)
ref = flow.FlowNet(hidden=128, depth=3); ref.load_state_dict(P["ref"]); bank = {}
for k, sd in P["bank"].items():
    m = flow.FlowNet(hidden=128, depth=3); m.load_state_dict(sd); bank[k] = m
sp = envs.make_splits(); tasks = envs.load_tasks()
T = pd.concat([pd.read_csv(os.path.join(envs.ROOT, "out", f"steer_transfer_{s}.csv")) for s in (0, 1)])
def run(name, evt, ex, off=0):
    S = []
    for j, tk in enumerate(evt):
        pol = flow.FlowPolicy(net, nrm, extra_v_fn=ex, seed=1000 + off + j)
        S.append(envs.run_episode(name, tk, pol, seed=off + j, stop_after_success=0)["success"])
    return float(np.mean(S)), len(S)
rows = []; rng = np.random.default_rng(0)
for name in (sp["U"] + sp["Q"])[shard::nsh]:
    ev, _ = envs.eval_and_adapt_tasks(name, tasks, 20); t = T[(T.target == name) & (T.proxy != "none")]
    top = t[t.succ == t.succ.max()]; pick = top.iloc[int(rng.integers(len(top)))].proxy
    b14, n = run(name, ev[6:], None, 6); p14, _ = run(name, ev[6:], steer.make_extra_v(bank[pick], ref, 1.0), 6)
    mix, _ = run(name, ev, steer.mixed_extra_v([bank[k] for k in sp["B"]], [1 / 26] * 26, ref, 1.0), 0)
    rows.append(dict(target=name, picked=pick, n_tied=len(top), sel6=float(t.succ.max()), base14=b14, picked14=p14, n14=n, uniform_mix20=mix,
                     median_proxy6=float(t.succ.median())))
    print(f"[{shard}] {name:26s} picked {pick:22s} (6-ep {t.succ.max():.2f}, ties {len(top)}) -> held-out14 {p14:.2f} vs base14 {b14:.2f} | uniform mix {mix:.2f}", flush=True)
with open(os.path.join(envs.ROOT, "out", f"steer_holdout_{shard}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
