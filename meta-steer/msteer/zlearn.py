"""Test-time inner loop that adapts ONLY the context mean mu of a latent-conditioned steering proxy (CAVIA-style), critic-free and group-relative.
Concepts: CAVIA (context adaptation), GRPO (advantages relative to a group of samples of the same prompt; here the prompt is a task instance and the
samples are context perturbations), evolution-strategies / fitness shaping with centered ranks and antithetic sampling (Salimans et al. 2017).
Ours: the policy being improved is the distribution N(mu, sigma^2 I) over steering contexts; the frozen flow policy + frozen proxy turn a context into
behaviour, so exploration is coherent over the episode and fully explained by z (no state confound)."""
import numpy as np, torch
from scipy.stats import rankdata
from msteer import flow, envs
from msteer.latent import make_extra_v_latent

def centered_ranks(succ, dense, dense_round=0.01):
    """Lexicographic key (success, return rounded to dense_round) -> centered ranks in [-0.5, 0.5]; ties share the average rank (all ties -> zeros)."""
    key = np.asarray(succ, np.float64) * 1e9 + np.round(np.asarray(dense, np.float64) / dense_round) * dense_round
    n = len(key)
    return np.zeros(n) if n < 2 else (rankdata(key, method="average") - 1) / (n - 1) - 0.5

def sim_runner(name, base_net, nrm, lnet, gamma):
    def run(z, task, seed):
        pol = flow.FlowPolicy(base_net, nrm, extra_v_fn=make_extra_v_latent(lnet, z, gamma), seed=seed)
        r = envs.run_episode(name, task, pol, seed=seed % 100000); return float(r["success"]), float(r["rew_sum"])
    return run

def sim_eval(name, base_net, nrm, lnet, gamma):
    def ev(z, ev_tasks):
        ex = make_extra_v_latent(lnet, z, gamma) if z is not None else None; S = []
        for j, tk in enumerate(ev_tasks):
            S.append(envs.run_episode(name, tk, flow.FlowPolicy(base_net, nrm, extra_v_fn=ex, seed=1000 + j), seed=j, stop_after_success=0)["success"])
        return np.array(S, float)
    return ev

def adapt_z(pool, ev_tasks, runner, eval_fn, dz, sigma, lr, G=8, M=2, rounds=32, eval_after=(4, 8, 16, 32), shuffle=False, seed=0, mu0=None, log=None, dense_round=0.01):
    """pool/ev_tasks: lists of task instances (disjoint). runner(z, task, seed) -> (success, dense). eval_fn(z, ev_tasks) -> per-instance success array.
    Round = M groups; a group = one fresh instance and G contexts z_i = mu + sigma*eps_i with antithetic pairs; advantages = centered ranks inside the group.
    Gradient (ascent) on mu: sum_groups sum_i A_i eps_i / (M G sigma), applied with Adam."""
    assert G % 2 == 0
    rng = np.random.default_rng(seed); srng = np.random.default_rng(seed + 777); torch.manual_seed(seed)
    mu = torch.nn.Parameter(torch.zeros(dz) if mu0 is None else mu0.clone().float()); opt = torch.optim.Adam([mu], lr=lr)
    out = dict(eval={}, mu={}, grp_succ=[], grp_dense=[]); ctr = 0
    if 0 in eval_after: out["eval"][0] = eval_fn(mu.detach().clone(), ev_tasks); out["mu"][0] = mu.detach().clone()
    for r in range(1, max(eval_after) + 1):
        grad = torch.zeros(dz); S_all, D_all = [], []
        for m in range(M):
            task = pool[int(rng.integers(len(pool)))]
            e = torch.randn(G // 2, dz, generator=torch.Generator().manual_seed(int(rng.integers(1 << 30)))); eps = torch.cat([e, -e])
            S, D = [], []
            for i in range(G):
                ctr += 1; z = (mu.detach() + sigma * eps[i]); s, d = runner(z, task, 10_000 * (seed + 1) + ctr)
                S.append(s); D.append(d)
                if log is not None: log.append((r, m, i, z.clone(), task, s, d))
            A = centered_ranks(S, D, dense_round)
            if shuffle: A = srng.permutation(A)
            grad += (torch.tensor(A, dtype=torch.float32)[:, None] * eps).sum(0); S_all += S; D_all += D
        grad = grad / (M * G * sigma); opt.zero_grad(); mu.grad = -grad; opt.step()
        out["grp_succ"].append(float(np.mean(S_all))); out["grp_dense"].append(float(np.mean(D_all)))
        if r in eval_after: out["eval"][r] = eval_fn(mu.detach().clone(), ev_tasks); out["mu"][r] = mu.detach().clone()
    return out

def sim_runner_phi(name, base_net, nrm, lnet, gamma, phi):
    """Return = potential difference Phi(s_T) - Phi(s_0) (the telescoped sum of r~ = Phi(s') - Phi(s)); success is the first key of the rank."""
    def run(z, task, seed):
        pol = flow.FlowPolicy(base_net, nrm, extra_v_fn=make_extra_v_latent(lnet, z, gamma), seed=seed)
        r = envs.run_episode(name, task, pol, seed=seed % 100000, record=True); p = phi(r["obs"]); return float(r["success"]), float(p[-1] - p[0])
    return run

def sim_eval_metrics(name, base_net, nrm, lnet, gamma, phi):
    """Full-length recorded evaluation of z; returns (eval_fn -> per-instance success, history list of metric dicts, one per call)."""
    from msteer import returns
    hist = []
    def ev(z, ev_tasks):
        ex = make_extra_v_latent(lnet, z, gamma); M = []
        for j, tk in enumerate(ev_tasks):
            M.append(returns.ep_metrics(envs.run_episode(name, tk, flow.FlowPolicy(base_net, nrm, extra_v_fn=ex, seed=1000 + j), seed=j, record=True), phi))
        hist.append({k: [m[k] for m in M] for k in M[0]}); return np.array([m["success"] for m in M], float)
    return ev, hist
