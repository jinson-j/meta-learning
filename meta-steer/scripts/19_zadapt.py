"""E4: context-space inner loop on the retrieval-reachable families. usage: python scripts/19_zadapt.py <shard> <nshards> <tag> [rounds] [seed]
tag '' = latent.pt (hidden 256), '512' = latent512.pt. Round = 2 groups x 8 contexts = 16 episodes; checkpoints at n = 64, 128, 256, 512 (rounds 4, 8, 16, 32)."""
import sys, os, time, warnings, csv, json; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, common, zlearn
shard, nsh, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; R = int(sys.argv[4]) if len(sys.argv) > 4 else 32; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
base, nrm, ref, bank = common.load_models(); lnet, E, names, rms = common.load_latent(tag); tasks = envs.load_tasks(); GAMMA = 1.0
FAM7 = ["drawer-open-v3", "drawer-close-v3", "button-press-v3", "dial-turn-v3", "coffee-pull-v3", "sweep-v3", "sweep-into-v3"]
CK = tuple(r for r in (4, 8, 16, 32, 64, 128) if r <= R); jobs = [(f, ctl) for f in FAM7 for ctl in ("true", "shuffled")][shard::nsh]; rows = []
for name, ctl in jobs:
    t0 = time.time(); ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20)
    o = zlearn.adapt_z(pool, ev, zlearn.sim_runner(name, base, nrm, lnet, GAMMA), zlearn.sim_eval(name, base, nrm, lnet, GAMMA), lnet.dz, 0.5 * rms, 0.1 * rms,
                       G=8, M=2, rounds=R, eval_after=(0,) + CK, shuffle=(ctl == "shuffled"), seed=seed)
    r = dict(tag=tag or "256", family=name, control=ctl, seed=seed,
             **{f"s20_n{16*k}": float(o["eval"][k].mean()) for k in (0,) + CK}, **{f"s14_n{16*k}": float(o["eval"][k][6:].mean()) for k in (0,) + CK},
             mu_norm=json.dumps({16 * k: round(float(o["mu"][k].norm()), 2) for k in (0,) + CK}), grp_succ=json.dumps([round(x, 3) for x in o["grp_succ"]]))
    rows.append(r)
    print(f"[{shard}] {r['tag']} {name:16s} {ctl:8s} base20 {r['s20_n0']:.2f} -> " + " ".join(f"n{16*k} {r[f's20_n{16*k}']:.2f}" for k in CK) + f" | |mu| {o['mu'][max(CK)].norm():.2f} ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(envs.ROOT, "out", f"zadapt{tag}_s{seed}_{shard}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
