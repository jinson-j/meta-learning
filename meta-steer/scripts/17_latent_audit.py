"""E2: audit of the latent steering + context-adaptation machinery (declared in exp_log.md section E). Run: python scripts/17_latent_audit.py"""
import sys, os, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs, common, zlearn, data
from msteer.latent import make_extra_v_latent
base, nrm, ref, bank = common.load_models(); lnet, E, names, rms = common.load_latent(); res = {}
def check(name, ok, detail=""): res[name] = bool(ok); print(("PASS " if ok else "FAIL ") + name + ("  | " + detail if detail else ""), flush=True)
D = data.load_demos(); obs = torch.from_numpy(nrm(D["obs"][1234].astype(np.float32)))[None]; x0 = torch.randn(1, 32, generator=torch.Generator().manual_seed(0))
# 1 null context -> exactly zero steering
ex0 = make_extra_v_latent(lnet, torch.zeros(16), 1.0); v = ex0(x0, torch.tensor([0.3]), obs)
check("1 z=0 gives exactly zero steering", float(v.abs().max()) == 0.0)
# 2 closure copies z
z = E[3].clone(); ex = make_extra_v_latent(lnet, z, 1.0); a = ex(x0, torch.tensor([0.3]), obs).clone(); z.mul_(0.0).add_(7.0); b = ex(x0, torch.tensor([0.3]), obs)
check("2 steering closure is immune to later in-place changes of z", torch.equal(a, b))
# 3 determinism and dependence on z
s1 = flow.sample(base, obs, 10, x0=x0, extra_v=make_extra_v_latent(lnet, E[3], 1.0)); s2 = flow.sample(base, obs, 10, x0=x0, extra_v=make_extra_v_latent(lnet, E[3], 1.0)); s3 = flow.sample(base, obs, 10, x0=x0, extra_v=make_extra_v_latent(lnet, E[11], 1.0)); s0 = flow.sample(base, obs, 10, x0=x0)
d = float((s1 - s3).abs().mean()); check("3 same z/noise -> identical sample; different z -> different sample; steered != unsteered", torch.equal(s1, s2) and d > 1e-3 and float((s1 - s0).abs().mean()) > 1e-3, f"|z3-z11|={d:.3f}")
# 4 centered ranks
r = zlearn.centered_ranks([0, 0, 1, 1, 0], [5., 1., 0., 3., 5.]); k = zlearn.centered_ranks([0, 0, 0, 0], [1., 1., 1., 1.]); q = zlearn.centered_ranks([1, 0], [0.0, 999.])
okr = abs(r.sum()) < 1e-9 and r[3] > r[2] > r[0] and r[0] == r[4] and r[1] < r[0] and np.allclose(k, 0) and q[0] > q[1] and abs(zlearn.centered_ranks([0, 0], [1.001, 1.004]).sum()) < 1e-9
check("4 centered ranks: sum 0, monotone, ties equal, constant -> 0, success dominates dense", okr)
# 5 + 6 recording runner on a synthetic return; group structure, antithetic pairs, climb
dz = 16; zstar = torch.randn(dz, generator=torch.Generator().manual_seed(3)); zstar = 2.0 * zstar / zstar.norm()
def make_runner(rec):
    def run(z, task, seed):
        rec.append((task, z.clone())); n = np.random.default_rng(seed).normal() * 0.3
        return 0.0, float(-(z - zstar).pow(2).sum() + task + n)             # task = instance offset (huge compared with the effect inside a group)
    return run
pool = [100.0 * i for i in range(30)]; rec = []; G, M, sig = 8, 2, 0.5
o = zlearn.adapt_z(pool, [0.0], make_runner(rec), lambda z, e: np.array([0.0]), dz, sig, 0.1, G=G, M=M, rounds=1, eval_after=(1,), seed=0)
okg = len(rec) == M * G and len({t for t, _ in rec[:G]}) == 1 and len({t for t, _ in rec[G:]}) == 1
mu = torch.zeros(dz); okp = all(torch.allclose(rec[g * G + i][1] + rec[g * G + i + G // 2][1], 2 * mu, atol=1e-6) for g in range(M) for i in range(G // 2))
check("5 a group = one instance, antithetic pairs symmetric around mu", okg and okp)
def climb(shuffle, seed):
    rec = []; o = zlearn.adapt_z(pool, [0.0], make_runner(rec), lambda z, e: np.array([0.0]), dz, sig, 0.1, G=G, M=M, rounds=40, eval_after=(40,), shuffle=shuffle, seed=seed)
    return float((o["mu"][40] - zstar).norm() / zstar.norm())
rt = [climb(False, s) for s in range(3)]; rs = [climb(True, s) for s in range(3)]
check("6 synthetic climb: true <= 0.35 of initial distance (3 seeds); shuffled >= 0.80 (3 seeds)", max(rt) <= 0.35 and min(rs) >= 0.80, f"true {np.round(rt,2)} shuffled {np.round(rs,2)}")
# 7 real rollout: logged chunk == chunk recomputed from the same noise and the same z; evaluation uses mu
tasks = envs.load_tasks(); name = "drawer-open-v3"; ev, pl = envs.eval_and_adapt_tasks(name, tasks, 20); zt = E[5] * 0.7
pol = flow.FlowPolicy(base, nrm, extra_v_fn=make_extra_v_latent(lnet, zt, 1.0), seed=42); e = envs.run_episode(name, pl[0], pol, seed=42, record=True)
o0 = torch.from_numpy(nrm(e["obs"][0]))[None]; xx = torch.randn(1, 32, generator=torch.Generator().manual_seed(42)); ch = flow.sample(base, o0, 10, x0=xx, extra_v=make_extra_v_latent(lnet, zt, 1.0)).reshape(-1)
okc = torch.allclose(ch, pol.log[0][1], atol=1e-6) and np.allclose(e["act"][:flow.EXEC], ch.reshape(8, 4).numpy()[:flow.EXEC], atol=1e-6)
calls = []; ev_fn = lambda z, evs: (calls.append(z.clone()), np.zeros(len(evs)))[1]
zlearn.adapt_z(pool, [0.0], make_runner([]), ev_fn, dz, sig, 0.1, G=G, M=M, rounds=2, eval_after=(0, 2), seed=0)
check("7a real rollout: logged chunk and executed actions equal the recomputation from (noise, z)", okc)
check("7b evaluation is called with mu (zero at n=0, nonzero after updates)", float(calls[0].abs().max()) == 0.0 and float(calls[1].abs().max()) > 0)
sr = zlearn.sim_runner(name, base, nrm, lnet, 1.0); s1_, d1_ = sr(E[5], pl[0], 7); s2_, d2_ = sr(E[5], pl[0], 7); s3_, d3_ = sr(torch.zeros(16), pl[0], 7)
check("7c sim runner is deterministic for fixed (z, task, seed), and z=0 equals the unsteered base policy", (s1_, d1_) == (s2_, d2_) and (s3_, d3_) == (lambda r: (float(r["success"]), float(r["rew_sum"])))(envs.run_episode(name, pl[0], flow.FlowPolicy(base, nrm, seed=7), seed=7)))
# 8 shaped runner and metric evaluation (phase 2)
from msteer import returns
name = "pick-place-v3"; ev, pl = envs.eval_and_adapt_tasks(name, tasks, 20); zt = E[2] * 0.5
s_, d_ = zlearn.sim_runner_phi(name, base, nrm, lnet, 1.0, returns.phi_slots)(zt, pl[1], 11)
e = envs.run_episode(name, pl[1], flow.FlowPolicy(base, nrm, extra_v_fn=make_extra_v_latent(lnet, zt, 1.0), seed=11), seed=11, record=True); O = e["obs"]
ph = lambda o: -np.linalg.norm(o[0:3] - o[4:7]) - np.linalg.norm(o[4:7] - o[36:39]) - (abs(o[11:14]).sum() > 1e-8) * np.linalg.norm(o[11:14] - o[36:39])
check("8a shaped return == Phi(s_T) - Phi(s_0) recomputed independently from the recorded observations", abs(d_ - (ph(O[-1]) - ph(O[0]))) < 1e-5 and s_ == float(e["success"]), f"{d_:+.4f} vs {ph(O[-1]) - ph(O[0]):+.4f}")
evf, hist = zlearn.sim_eval_metrics(name, base, nrm, lnet, 1.0, returns.phi_slots); sa = evf(zt, ev[:4]); sb = zlearn.sim_eval(name, base, nrm, lnet, 1.0)(zt, ev[:4])
mv = np.array(hist[0]["moved"]); okm = np.allclose(sa, sb) and set(np.unique(mv)) <= {0.0, 1.0}
e0 = envs.run_episode(name, ev[0], flow.FlowPolicy(base, nrm, extra_v_fn=make_extra_v_latent(lnet, zt, 1.0), seed=1000), seed=0, record=True); O0 = e0["obs"]
okm &= abs(hist[0]["min_hand_obj"][0] - np.linalg.norm(O0[:, 0:3] - O0[:, 4:7], axis=1).min()) < 1e-6 and abs(hist[0]["dphi"][0] - (ph(O0[-1]) - ph(O0[0]))) < 1e-5
check("8b evaluation metrics: success equals the early-stop evaluation; min hand-object distance and dPhi recomputed independently match", okm)
print("\nSUMMARY:", sum(res.values()), "of", len(res), "checks passed"); print("ALL PASS" if all(res.values()) else "FAILURES PRESENT")
