"""B1: bandit selection over the proxy bank at budget B in {16,32,64}. usage: python scripts/09_bandit_retrieval.py <shard> <nshards> [reps]"""
import sys, os, time, warnings, csv, zlib
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, steer

shard, nsh = int(sys.argv[1]), int(sys.argv[2]); REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); net.eval(); nrm = flow.Normalizer.from_state(c["norm"])
P = torch.load(os.path.join(envs.ROOT, "cache", "proxies.pt"), weights_only=False)
ref = flow.FlowNet(hidden=128, depth=3); ref.load_state_dict(P["ref"]); ref.eval(); bank = {}
for k, sd in P["bank"].items():
    m = flow.FlowNet(hidden=128, depth=3); m.load_state_dict(sd); m.eval(); bank[k] = m
sp = envs.make_splits(); tasks = envs.load_tasks(); bucket = {n: k for k, v in sp.items() for n in v}
PROX = list(sp["B"]); ARMS = ["none"] + PROX
def extra(arm): return None if arm == "none" else steer.make_extra_v(bank[arm], ref, 1.0)
KF = {16: 2, 32: 4, 64: 6}

for target in (sp["U"] + sp["Q"])[shard::nsh]:
    t0 = time.time(); ev, pool = envs.eval_and_adapt_tasks(target, tasks, 20); pulls, evals, rows = {}, {}, []
    def pull(arm, rep, t):
        key = (arm, rep, t)
        if key not in pulls:
            r = np.random.default_rng(zlib.crc32(f"{target}|{arm}|{rep}|{t}".encode()))
            tk = pool[int(r.integers(len(pool)))]; sd = int(r.integers(1 << 30))
            o = envs.run_episode(target, tk, flow.FlowPolicy(net, nrm, extra_v_fn=extra(arm), seed=sd), seed=sd % 100000)
            pulls[key] = (float(o["success"]), float(o["rew_sum"]))
        return pulls[key]
    def eval_arm(arm):
        if arm not in evals:
            ex = extra(arm); S = []
            for j, tk in enumerate(ev[6:]):
                S.append(envs.run_episode(target, tk, flow.FlowPolicy(net, nrm, extra_v_fn=ex, seed=1000 + 6 + j), seed=6 + j, stop_after_success=0)["success"])
            evals[arm] = float(np.mean(S))
        return evals[arm]
    def score(arm, rep, n, scorer):
        v = np.array([pull(arm, rep, t) for t in range(n)]); s, d = v[:, 0].mean(), v[:, 1].mean()
        return {"succ": (s, 0.0), "dense": (d, 0.0), "succ_dense": (s, d)}[scorer]
    base14 = eval_arm("none")
    for rep in range(REPS):
        for B in (16, 32, 64):
            r = np.random.default_rng(zlib.crc32(f"{target}|sub|{B}|{rep}".encode())); m = min(27, B // 2)
            sub = ["none"] + [PROX[i] for i in r.permutation(len(PROX))[:m - 1]]; tb = r.random(len(ARMS))
            for scorer in ("succ_dense", "succ", "dense", "random"):
                if scorer == "random":
                    pick = PROX[int(r.integers(len(PROX)))]; used = 0
                else:
                    s1 = {a: score(a, rep, 1, scorer) for a in sub}
                    fin = sorted(sub, key=lambda a: (s1[a], tb[ARMS.index(a)]), reverse=True)[:KF[B]]
                    each = (B - m) // len(fin)
                    fs = {a: score(a, rep, 1 + each, scorer) for a in fin}
                    pick = max(fin, key=lambda a: (fs[a], tb[ARMS.index(a)])); used = m + each * len(fin)
                rows.append(dict(target=target, bucket=bucket[target], B=B, scorer=scorer, rep=rep, picked=pick, used=used, picked14=eval_arm(pick), base14=base14))
    with open(os.path.join(envs.ROOT, "out", f"bandit_{target}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    g = lambda B, sc: np.mean([r["picked14"] - r["base14"] for r in rows if r["B"] == B and r["scorer"] == sc])
    print(f"[{shard}] {target:26s} base14 {base14:.2f} | gain B32 succ_dense {g(32,'succ_dense'):+.2f} dense {g(32,'dense'):+.2f} succ {g(32,'succ'):+.2f} random {g(32,'random'):+.2f} | pulls {len(pulls)} evals {len(evals)} ({time.time()-t0:.0f}s)", flush=True)
