"""E3: representability of the latent proxy. usage: python scripts/18_latent_represent.py <shard> <nshards> [tag]
(a) matched: each B family with its own context on 8 evaluation instances vs the unsteered base; (b) borrowed: 7 retrieval-reachable families x 26 contexts + base on 20 evaluation instances."""
import sys, os, time, warnings, csv; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, common
from msteer.latent import make_extra_v_latent
shard, nsh = int(sys.argv[1]), int(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else ""
base, nrm, ref, bank = common.load_models(); lnet, E, names, rms = common.load_latent(tag); tasks = envs.load_tasks()
def succ(name, evt, ex, off=0):
    return float(np.mean([envs.run_episode(name, tk, flow.FlowPolicy(base, nrm, extra_v_fn=ex, seed=1000 + off + j), seed=off + j, stop_after_success=0)["success"] for j, tk in enumerate(evt)]))
rows = []; FAM7 = ["drawer-open-v3", "drawer-close-v3", "button-press-v3", "dial-turn-v3", "coffee-pull-v3", "sweep-v3", "sweep-into-v3"]
jobs = [("matched", n, None) for n in names] + [("borrowed", f, None) for f in FAM7]
for kind, name, _ in jobs[shard::nsh]:
    t0 = time.time(); ev, _ = envs.eval_and_adapt_tasks(name, tasks, 20)
    if kind == "matched":
        b = succ(name, ev[:8], None); m = succ(name, ev[:8], make_extra_v_latent(lnet, E[names.index(name)], 1.0))
        rows.append(dict(kind=kind, family=name, ctx="own", base=b, steered=m)); print(f"[{shard}] matched {name:24s} base {b:.2f} own-context {m:.2f} ({time.time()-t0:.0f}s)", flush=True)
    else:
        b = succ(name, ev, None); S = {names[k]: succ(name, ev, make_extra_v_latent(lnet, E[k], 1.0)) for k in range(len(names))}
        top = max(S, key=S.get)
        for k, v in S.items(): rows.append(dict(kind=kind, family=name, ctx=k, base=b, steered=v))
        print(f"[{shard}] borrowed {name:18s} base {b:.2f} best context {top} {S[top]:.2f} (gain {S[top]-b:+.2f}) ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(envs.ROOT, "out", f"latent_represent{tag}_{shard}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
