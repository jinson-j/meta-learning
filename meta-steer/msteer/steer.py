"""PPS-style proxy steering of the frozen base flow policy.
Concept source: Proxy Policy Steering (v = v_base + g * (v_task - v_ref), computed inside the Euler denoising loop).
Ours: the proxies are small flow nets over the same chunk space; the task proxy is later *updated at test time* by the inner loop and
warm-started by a learned gate over the per-family bank (neither is part of PPS, which trains each task proxy on ~50 demos of that task)."""
import torch
from msteer import flow

def make_extra_v(task_net, ref_net, gamma):
    """Returns extra_v(x, t, obs_n) = gamma * (v_task - v_ref). task_net may be None (then no steering)."""
    if task_net is None or gamma == 0:
        return None
    task_net.eval(); ref_net.eval()
    def f(x, t, obs_n):
        with torch.no_grad():
            return gamma * (task_net(obs_n, x, t) - ref_net(obs_n, x, t))
    return f

def mixed_extra_v(task_nets, weights, ref_net, gamma):
    """Bank mixture: sum_i w_i * (v_i - v_ref), the form a learned gate will use as a warm start (weights sum to 1)."""
    for n in task_nets: n.eval()
    ref_net.eval()
    def f(x, t, obs_n):
        with torch.no_grad():
            vr = ref_net(obs_n, x, t)
            return gamma * sum(w * (n(obs_n, x, t) - vr) for w, n in zip(weights, task_nets))
    return f
