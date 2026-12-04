"""D1: unit audit of the test-time update machinery (declared in exp_log.md section D). Run: python scripts/14_audit_learner.py"""
import sys, os, copy, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, inner, steer, common, data

net, nrm, ref, bank = common.load_models(); res = {}
def check(name, ok, detail=""):
    res[name] = bool(ok); print(("PASS " if ok else "FAIL ") + name + ("  | " + detail if detail else ""), flush=True)

def fresh_task(): 
    t = copy.deepcopy(ref)
    for p in t.parameters(): p.requires_grad_(True)
    return t

# a real, in-distribution observation (normalised) from the demos
D = data.load_demos(); i0 = 1234
obs = torch.from_numpy(nrm(D["obs"][i0].astype(np.float32)))[None]
g = torch.Generator().manual_seed(0)
def steered_samples(task, gamma, n=256, seed=1):
    gg = torch.Generator().manual_seed(seed); x0 = torch.randn(n, net.h * 4, generator=gg)
    return flow.sample(net, obs.repeat(n, 1), 10, x0=x0, extra_v=steer.make_extra_v(task, ref, gamma))

# ---- 1. convention consistency: fit_weighted target <-> steered sampler
target = torch.zeros(32); target[0::4] = 0.6; target[1::4] = -0.5; target[2::4] = 0.3; target[3::4] = 0.9   # chunk (8,4) flattened, inside [-1,1]
N = 512; O = obs.repeat(N, 1); C = target[None].repeat(N, 1); W = torch.ones(N)
d_before = {gm: float((steered_samples(fresh_task(), gm) - target).abs().mean()) for gm in (1.0, 0.4)}
print("untrained distance to target:", d_before)
for steps in (150, 600):
    for gm in (1.0, 0.4):
        t = fresh_task(); inner.fit_weighted(t, ref, net, O, C, W, gm, 3e-4, steps, seed=3)
        d = float((steered_samples(t, gm) - target).abs().mean()); res[f"d_{steps}_{gm}"] = d
        print(f"  steps {steps:4d} gamma {gm}: mean|sample-target| = {d:.4f}  (before {d_before[gm]:.4f}, ratio {d/d_before[gm]:.3f})")
ok1 = res["d_150_1.0"] < 0.25 * d_before[1.0] and res["d_150_1.0"] < 0.10 and res["d_150_0.4"] <= 0.5 * d_before[0.4]
check("1 convention consistency (150 steps, as declared)", ok1,
      f"g=1: {res['d_150_1.0']:.3f}<{0.25*d_before[1.0]:.3f}&<0.10 ; g=0.4: {res['d_150_0.4']:.3f}<={0.5*d_before[0.4]:.3f}")

# ---- 2. weight selectivity (3:1) and zero-weight exclusion through pack
c1 = torch.full((32,), 0.6); c2 = torch.full((32,), -0.6)
O2 = obs.repeat(2 * N, 1); C2 = torch.cat([c1[None].repeat(N, 1), c2[None].repeat(N, 1)]); W2 = torch.cat([torch.full((N,), 3.0), torch.ones(N)])
for steps in (150, 600):
    t = fresh_task(); inner.fit_weighted(t, ref, net, O2, C2, W2, 1.0, 3e-4, steps, seed=4)
    s = steered_samples(t, 1.0, 512); n1 = float(((s - c1).norm(dim=1) < (s - c2).norm(dim=1)).float().mean()); res[f"sel_{steps}"] = n1
    print(f"  weights 3:1, steps {steps}: fraction of steered samples nearer the weight-3 target = {n1:.3f} (ideal 0.75)")
check("2a weight selectivity (150 steps, as declared)", res["sel_150"] > 0.60, f"{res['sel_150']:.3f} > 0.60")
logs = [[(obs[0], c1)] * 8, [(obs[0], c2)] * 8]
pk = inner.pack(logs, inner.episode_weights(np.array([1.5, -1.5]), "relu"))
check("2b zero-weight episode is excluded from the fit set (pack)", pk is not None and len(pk[0]) == 8 and bool((pk[1] == c1).all()))

# ---- 3. only the task proxy learns
base0 = copy.deepcopy(net.state_dict()); ref0 = copy.deepcopy(ref.state_dict()); t = fresh_task(); t0 = copy.deepcopy(t.state_dict())
inner.fit_weighted(t, ref, net, O, C, W, 1.0, 3e-4, 50, seed=5)
same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)
changed = any(not torch.equal(t.state_dict()[k], t0[k]) for k in t0)
check("3 base and reference bit-identical, task proxy changed", same(base0, net.state_dict()) and same(ref0, ref.state_dict()) and changed)
check("3b base/ref have requires_grad False and received no grads", all((not p.requires_grad) and p.grad is None for p in list(net.parameters()) + list(ref.parameters())))

# ---- 4. advantages and packing
R = np.array([1., 2, 3, 4, 5, 6, 7, 8.]); A = inner.group_advantages(R)
okA = abs(A.mean()) < 1e-9 and (np.argsort(A) == np.argsort(R)).all()
w = inner.episode_weights(A, "relu"); okW = ((w > 0) == (R > R.mean())).all() and np.allclose(w[w > 0], A[A > 0])
As = inner.group_advantages(R, np.random.default_rng(1)); okS = np.allclose(np.sort(As), np.sort(A)) and not np.allclose(As, A)
wa = inner.episode_weights(A, "awr"); okAwr = np.allclose(wa, np.minimum(np.exp(A), 20)) and (wa > 0).all()
lens = [3, 5, 4, 2, 6, 3, 4, 5]; logs = [[(torch.full((39,), 100.0 * i + j), torch.full((32,), 100.0 * i + j + .5)) for j in range(lens[i])] for i in range(8)]
pk = inner.pack(logs, w); keep = [i for i in range(8) if w[i] > 0]
okP = pk is not None and len(pk[0]) == sum(lens[i] for i in keep)
rows = [(i, j) for i in keep for j in range(lens[i])]
okP &= all(float(pk[0][r, 0]) == 100.0 * i + j and float(pk[1][r, 0]) == 100.0 * i + j + .5 and abs(float(pk[2][r]) - w[i]) < 1e-6 for r, (i, j) in enumerate(rows))
check("4a advantages: mean 0 and order preserving", okA); check("4b relu weights keep exactly above-mean episodes", okW)
check("4c shuffled control is a permutation of the same advantages", okS); check("4d awr weights = min(exp(A),20), all positive", okAwr)
check("4e pack: row count, obs/chunk alignment and per-row weights correct", okP)
Z = inner.group_advantages(np.zeros(8)); Zc = inner.group_advantages(np.full(8, 5.0))
check("4f constant returns -> zero advantages, no NaN, no update (pack returns None)", np.isfinite(Z).all() and np.isfinite(Zc).all() and inner.pack(logs, inner.episode_weights(Z, "relu")) is None)

# ---- 5. logging alignment in a real rollout with steering ON
tasks = envs.load_tasks(); name = "reach-v3"; ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20)
pick = "handle-pull-v3" if "handle-pull-v3" in bank else list(bank)[0]
ex = steer.make_extra_v(bank[pick], ref, 1.0)
pol = flow.FlowPolicy(net, nrm, extra_v_fn=ex, seed=7); ep = envs.run_episode(name, pool[0], pol, seed=7, record=True)
nlog = len(pol.log); okN = nlog == int(np.ceil(len(ep["act"]) / flow.EXEC))
okA_ = True; okO = True
for i, (o, ch) in enumerate(pol.log):
    a = ch.reshape(flow.H, 4).numpy()[:flow.EXEC]; ex_ = ep["act"][flow.EXEC * i: flow.EXEC * i + flow.EXEC]
    okA_ &= np.allclose(a, ex_[:len(a)], atol=1e-6); okO &= np.allclose(o.numpy(), nrm(ep["obs"][flow.EXEC * i]), atol=1e-5)
check("5a number of logged replans = ceil(T/EXEC)", okN, f"{nlog} logs for {len(ep['act'])} steps")
check("5b logged chunk[:EXEC] == actions actually executed", okA_); check("5c logged obs == normalised obs at the replan step", okO)
pol0 = flow.FlowPolicy(net, nrm, extra_v_fn=None, seed=7); pol1 = flow.FlowPolicy(net, nrm, extra_v_fn=ex, seed=7)
o0 = torch.from_numpy(nrm(ep["obs"][0]))[None]; x0 = torch.randn(1, 32, generator=torch.Generator().manual_seed(7))
dsteer = float((flow.sample(net, o0, 10, x0=x0, extra_v=ex) - flow.sample(net, o0, 10, x0=x0)).abs().mean())
check("5d steering hook is live in the rollout path (steered != unsteered sample from the same noise)", dsteer > 1e-3, f"mean|diff| = {dsteer:.4f}")
# 5e. alignment also holds with exploration noise / episode bias switched on (the logged chunk must be what was executed)
for kw in (dict(act_noise=0.3), dict(episode_bias=0.3)):
    p = flow.FlowPolicy(net, nrm, extra_v_fn=ex, seed=9, **kw); e = envs.run_episode(name, pool[1], p, seed=9, record=True); okk = len(p.log) == 50
    for i, (o, ch) in enumerate(p.log): okk &= np.allclose(ch.reshape(flow.H, 4).numpy()[:flow.EXEC], e["act"][flow.EXEC * i: flow.EXEC * i + flow.EXEC], atol=1e-6) and np.allclose(o.numpy(), nrm(e["obs"][flow.EXEC * i]), atol=1e-5)
    p0 = flow.FlowPolicy(net, nrm, extra_v_fn=ex, seed=9); e0 = envs.run_episode(name, pool[1], p0, seed=9, record=True)
    check(f"5e logged chunks == executed actions with {list(kw)[0]} on (and the behaviour differs from the noise-free rollout)", okk and not np.allclose(e["act"], e0["act"]))
print("\nSUMMARY:", sum(v for k, v in res.items() if k[0].isdigit()), "of", sum(1 for k in res if k[0].isdigit()), "checks passed")
print("ALL PASS" if all(v for k, v in res.items() if k[0].isdigit()) else "FAILURES PRESENT")
