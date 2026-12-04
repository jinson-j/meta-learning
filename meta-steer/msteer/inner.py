"""Test-time inner loop: critic-free group-relative, advantage-weighted flow-matching update of the steering (task) proxy.
Concepts: group-relative advantages (GRPO-style; Flow-GRPO / pi-RL apply this family of updates to flow policies) and reward-weighted regression.
Ours: only the small task proxy is trained (base + reference frozen), the loss is the flow-matching loss of the *steered* velocity, episodes use fresh
instances of the family each time, and the return can come from any reward source (oracle dense reward here; the learned proposer later)."""
import copy, numpy as np, torch
from msteer import flow, steer, envs, returns

def group_advantages(R, shuffle_rng=None):
    R = np.asarray(R, np.float64); A = (R - R.mean()) / (R.std() + 0.02 * abs(R.mean()) + 1e-8)
    if shuffle_rng is not None: A = shuffle_rng.permutation(A)      # control: same data, advantages detached from outcomes
    return A

def episode_weights(adv, weighting):
    """relu: only above-average episodes (current rule). awr: advantage-weighted regression, w = exp(A) clipped; uses every episode."""
    if weighting == "relu": return np.maximum(adv, 0.0)
    if weighting == "awr": return np.minimum(np.exp(adv), 20.0)
    raise ValueError(weighting)

def pack(logs, w_ep):
    keep = [i for i, w in enumerate(w_ep) if w > 0]
    if not keep: return None
    O = torch.stack([o for i in keep for o, _ in logs[i]]); C = torch.stack([c for i in keep for _, c in logs[i]])
    W = torch.tensor([w_ep[i] for i in keep for _ in logs[i]], dtype=torch.float32)
    return O, C, W

def fit_weighted(task_net, ref_net, base_net, O, C, W, gamma, lr, steps, bs=256, seed=0):
    """Weighted flow-matching loss of the STEERED velocity v_base + g(v_task - v_ref); only task_net is trained."""
    g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(task_net.parameters(), lr, weight_decay=0.0); task_net.train(); last = 0.0
    for _ in range(steps):
        idx = torch.randint(len(O), (min(bs, len(O)),), generator=g)
        o, x1, w = O[idx], C[idx], W[idx]
        x0 = torch.randn(x1.shape, generator=g); t = torch.rand(len(x1), generator=g)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        with torch.no_grad(): vb = base_net(o, xt, t); vr = ref_net(o, xt, t)
        v = vb + gamma * (task_net(o, xt, t) - vr)
        l = (((v - (x1 - x0)) ** 2).mean(-1) * w).sum() / w.sum()
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(task_net.parameters(), 1.0); opt.step(); last = float(l)
    task_net.eval(); return last

def update_proxy(task_net, ref_net, base_net, logs, adv, gamma, lr, steps, bs=256, seed=0, weighting="relu"):
    pk = pack(logs, episode_weights(adv, weighting))
    return 0.0 if pk is None else fit_weighted(task_net, ref_net, base_net, *pk, gamma, lr, steps, bs, seed)

def rollout_group(name, tasks_pool, base_net, nrm, task_net, ref_net, gamma, G, rng, seed0, return_fn=None, metrics_out=None, phi=None, act_noise=0.0, episode_bias=0.0):
    """G full-length episodes on fresh instances sampled from the adaptation pool. Returns returns, success flags, logs."""
    ex = steer.make_extra_v(task_net, ref_net, gamma); R, S, L = [], [], []
    for j in range(G):
        tk = tasks_pool[int(rng.integers(len(tasks_pool)))]
        pol = flow.FlowPolicy(base_net, nrm, extra_v_fn=ex, seed=seed0 + j, act_noise=act_noise, episode_bias=episode_bias)
        r = envs.run_episode(name, tk, pol, seed=seed0 + j, record=(return_fn is not None or metrics_out is not None))
        R.append(return_fn(r) if return_fn is not None else r["rew_sum"]); S.append(r["success"]); L.append(pol.log)
        if metrics_out is not None: metrics_out.append(returns.ep_metrics(r, phi))
    return np.array(R), np.array(S), L

def evaluate(name, ev_tasks, base_net, nrm, task_net, ref_net, gamma):
    ex = steer.make_extra_v(task_net, ref_net, gamma); S = []
    for j, tk in enumerate(ev_tasks):
        pol = flow.FlowPolicy(base_net, nrm, extra_v_fn=ex, seed=1000 + j)
        S.append(envs.run_episode(name, tk, pol, seed=j, stop_after_success=0)["success"])
    return float(np.mean(S))

def evaluate_metrics(name, ev_tasks, base_net, nrm, task_net, ref_net, gamma, phi=None):
    """Full-length episodes on the evaluation instances; mean of success / contact / distance / dense-return / potential metrics."""
    ex = steer.make_extra_v(task_net, ref_net, gamma); M = []
    for j, tk in enumerate(ev_tasks):
        pol = flow.FlowPolicy(base_net, nrm, extra_v_fn=ex, seed=1000 + j)
        M.append(returns.ep_metrics(envs.run_episode(name, tk, pol, seed=j, record=True), phi))
    return {k: float(np.mean([m[k] for m in M])) for k in M[0]}

def adapt(name, tasks, base_net, nrm, ref_net, gamma=1.0, lr=1e-3, steps=50, G=8, rounds=4, eval_after=(1, 2, 4), n_eval=20,
          shuffle=False, seed=0, weighting="relu", buffer=False, init_net=None, return_fn=None, eval_fn=None, phi=None, act_noise=0.0, episode_bias=0.0):
    """Full inner loop on one family. Returns dict round->(success on eval instances), plus the per-round group success and returns."""
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20); ev = ev[:n_eval]
    task_net = copy.deepcopy(init_net if init_net is not None else ref_net)   # init_net: warm start (e.g. a retrieved proxy)
    for p in task_net.parameters(): p.requires_grad_(True)     # ref may be frozen; the task proxy is the one trainable object
    rng = np.random.default_rng(seed); srng = np.random.default_rng(seed + 777)
    out = dict(eval={}, grp_succ=[], grp_ret=[]); bufs = []
    out["grp_metrics"] = []
    if 0 in eval_after: out["eval"][0] = eval_fn(task_net, ev) if eval_fn else evaluate(name, ev, base_net, nrm, task_net, ref_net, gamma)
    for r in range(1, rounds + 1):
        mo = [] if return_fn is not None else None
        R, S, L = rollout_group(name, pool, base_net, nrm, task_net, ref_net, gamma, G, rng, seed0=10_000 * (seed + 1) + 100 * r, return_fn=return_fn, metrics_out=mo, phi=phi, act_noise=act_noise, episode_bias=episode_bias)
        if mo is not None: out["grp_metrics"].append({k: float(np.mean([m[k] for m in mo])) for k in mo[0]})
        out["grp_succ"].append(float(S.mean())); out["grp_ret"].append(float(R.mean()))
        pk = pack(L, episode_weights(group_advantages(R, srng if shuffle else None), weighting))
        if pk is not None:
            if buffer:
                bufs.append(pk); pk = tuple(torch.cat([b[i] for b in bufs]) for i in range(3))
            fit_weighted(task_net, ref_net, base_net, *pk, gamma, lr, steps, seed=seed * 100 + r)
        if r in eval_after: out["eval"][r] = eval_fn(task_net, ev) if eval_fn else evaluate(name, ev, base_net, nrm, task_net, ref_net, gamma)
    return out
