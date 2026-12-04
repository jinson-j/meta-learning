"""E4: oracle-reward ceiling for the inner loop (Meta-World dense reward as the return).
mode tune:  U families only, 4 configs (lr x steps), n=16 adaptation eps, 10 eval instances, true advantages. -> out/tune_<shard>.csv
mode final: all U+Q families, fixed config, true vs shuffled advantages, eval after n=8/16/32 on 20 instances. -> out/oracle_<tag>_<shard>.csv
usage: python scripts/07_oracle_ceiling.py tune <shard> <nshards> | final <shard> <nshards> <lr> <steps> [seed]"""
import sys, os, time, warnings, csv, itertools
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, inner

mode, shard, nsh = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); net.eval(); nrm = flow.Normalizer.from_state(c["norm"])
P = torch.load(os.path.join(envs.ROOT, "cache", "proxies.pt"), weights_only=False)
ref = flow.FlowNet(hidden=128, depth=3); ref.load_state_dict(P["ref"]); ref.eval()
for p in list(net.parameters()) + list(ref.parameters()): p.requires_grad_(False)
sp = envs.make_splits(); tasks = envs.load_tasks(); bucket = {n: k for k, v in sp.items() for n in v}
rows = []
if mode == "tune":
    for name in sp["U"][shard::nsh]:
        ev, _ = envs.eval_and_adapt_tasks(name, tasks, 20); base10 = inner.evaluate(name, ev[:10], net, nrm, None, ref, 0.0)
        for lr, steps in itertools.product((3e-4, 1e-3), (50, 150)):
            t0 = time.time(); o = inner.adapt(name, tasks, net, nrm, ref, 1.0, lr, steps, G=8, rounds=2, eval_after=(2,), n_eval=10, seed=0)
            rows.append(dict(family=name, lr=lr, steps=steps, base10=base10, n16=o["eval"][2], grp_succ=np.mean(o["grp_succ"])))
            print(f"[{shard}] {name:22s} lr {lr:g} steps {steps:3d}: base {base10:.2f} -> n16 {o['eval'][2]:.2f} ({time.time()-t0:.0f}s)", flush=True)
    out = f"tune_{shard}.csv"
else:
    lr, steps = float(sys.argv[4]), int(sys.argv[5]); seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    fams = os.environ["MS_FAMS"].split(",") if os.environ.get("MS_FAMS") else sp["U"] + sp["Q"]
    for name in fams[shard::nsh]:
        ev, _ = envs.eval_and_adapt_tasks(name, tasks, 20); t0 = time.time(); base20 = inner.evaluate(name, ev, net, nrm, None, ref, 0.0)
        for shuf in (False, True):
            o = inner.adapt(name, tasks, net, nrm, ref, 1.0, lr, steps, G=8, rounds=4, eval_after=(1, 2, 4), n_eval=20, shuffle=shuf, seed=seed)
            rows.append(dict(family=name, bucket=bucket[name], control="shuffled" if shuf else "true", seed=seed, base20=base20,
                             n8=o["eval"][1], n16=o["eval"][2], n32=o["eval"][4], grp_succ=";".join(f"{x:.2f}" for x in o["grp_succ"]),
                             grp_ret=";".join(f"{x:.0f}" for x in o["grp_ret"])))
            print(f"[{shard}] {name:22s} {rows[-1]['control']:8s} base {base20:.2f} n8 {o['eval'][1]:.2f} n16 {o['eval'][2]:.2f} n32 {o['eval'][4]:.2f} ({time.time()-t0:.0f}s)", flush=True)
    out = f"oracle{os.environ.get('MS_TAG', '')}_s{seed}_{shard}.csv"
with open(os.path.join(envs.ROOT, "out", out), "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
