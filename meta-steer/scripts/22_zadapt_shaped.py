"""Phase 2: context-space inner loop with the FIXED potential as the return (key = (success, Phi(s_T) - Phi(s_0))). usage: python scripts/22_zadapt_shaped.py <shard> <nshards> <tag> [rounds] [seed] [controls: both|true]
Families = the potential-validated set (out/potential_validation.csv)."""
import sys, os, time, warnings, csv, json; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch
from msteer import flow, envs, common, zlearn, returns
shard, nsh, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; R = int(sys.argv[4]) if len(sys.argv) > 4 else 32; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
ctls = {"both": ("true", "shuffled"), "true": ("true",), "shuffled": ("shuffled",)}[sys.argv[6] if len(sys.argv) > 6 else "both"]
base, nrm, ref, bank = common.load_models(); lnet, E, names, rms = common.load_latent(tag); tasks = envs.load_tasks(); GAMMA = 1.0; phi = returns.phi_slots
V = pd.read_csv(os.path.join(envs.ROOT, "out", "potential_validation.csv")); FAMS = os.environ["MS_FAMS"].split(",") if os.environ.get("MS_FAMS") else list(V[V.valid].family); SUF = os.environ.get("ZS_SUFFIX", "")
CK = tuple(r for r in (4, 8, 16, 32, 64, 128) if r <= R); jobs = [(f, c) for f in FAMS for c in ctls][shard::nsh]; rows = []
for name, ctl in jobs:
    t0 = time.time(); ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20); evf, hist = zlearn.sim_eval_metrics(name, base, nrm, lnet, GAMMA, phi)
    o = zlearn.adapt_z(pool, ev, zlearn.sim_runner_phi(name, base, nrm, lnet, GAMMA, phi), evf, lnet.dz, 0.5 * rms, 0.1 * rms, G=8, M=2, rounds=R, eval_after=(0,) + CK,
                       shuffle=(ctl == "shuffled"), seed=seed, dense_round=0.001)
    ks = (0,) + CK; r = dict(tag=tag or "256", family=name, control=ctl, seed=seed, rounds=R)
    for k, h in zip(ks, hist):
        n = 16 * k; r[f"s_n{n}"] = float(np.mean(h["success"])); r[f"moved_n{n}"] = float(np.mean(h["moved"])); r[f"minho_n{n}"] = float(np.mean(h["min_hand_obj"])); r[f"dphi_n{n}"] = float(np.mean(h["dphi"]))
    r["grp_succ"] = json.dumps([round(x, 3) for x in o["grp_succ"]]); rows.append(r)
    print(f"[{shard}] {r['tag']} {name:20s} {ctl:8s} succ " + " ".join(f"{r[f's_n{16*k}']:.2f}" for k in ks) + " | moved " + " ".join(f"{r[f'moved_n{16*k}']:.2f}" for k in ks) + " | min hand-obj(m) " + " ".join(f"{r[f'minho_n{16*k}']:.2f}" for k in ks) + f" ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(envs.ROOT, "out", f"zshaped{tag}{SUF}_s{seed}_{shard}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
