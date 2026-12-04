"""Test-time inner loop: critic-free, group-relative evolution-strategies search over the steering CONTEXT.

Concepts: CAVIA (only a small context is adapted at test time; shared weights frozen); GRPO (advantages are computed relative to a *group* of samples
of the same prompt - here the prompt is one task instance and the samples are context perturbations; no learned critic/value function);
evolution strategies with antithetic sampling and centered-rank fitness shaping (Salimans et al. 2017).
Ours: the "policy" being improved is the Gaussian N(mu, sigma^2 I) over steering contexts. The frozen flow policy + frozen proxy turn one sampled context
into one whole coherent episode, so exploration is explained entirely by z (no state confound - the failure of the weight-space variant).

Round r: M groups; a group = one task instance (drawn from the ADAPTATION pool) x G contexts z_i = mu + sigma eps_i (antithetic pairs).
Advantages = centered ranks of the key (success, return) inside the group (ties share a rank; an all-tied group contributes zero). Update (ascent):
    g = sum_groups sum_i A_i eps_i / (M G sigma);   mu <- Adam(mu, g).
The return is the env's dense reward ("true", only legitimate inside the meta-training subset), or the learned potential return
Phi(s_T) - Phi(s_0) - lambda * smoothness ("phi"), or nothing ("success_only")."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import torch
from scipy.stats import rankdata
from metasteer.envs.rollout import Job
from metasteer.models import proposer as PH


def centered_ranks(succ, ret, tol):
    """Lexicographic key (success, return rounded to tol) -> centered ranks in [-0.5, 0.5]. Ties share the average rank; all ties -> zeros."""
    key = np.asarray(succ, np.float64) * 1e9 + (np.round(np.asarray(ret, np.float64) / tol) * tol if tol > 0 else np.asarray(ret, np.float64))
    n = len(key)
    return np.zeros(n) if n < 2 else (rankdata(key, method="average") - 1) / (n - 1) - 0.5


@dataclass
class InnerResult:
    mu: torch.Tensor
    stats: list = field(default_factory=list)       # per round: dict(round, succ, ret, grad_norm, mu_norm, tie_frac)
    groups: list = field(default_factory=list)      # if collect: (round, m, [Episode]) for every group
    n_episodes: int = 0


def episode_returns_for_key(ep_list, key_mode, phi, lam, device):
    """Return values that fill the 2nd component of the key."""
    if key_mode == "true":
        return np.array([e.dense for e in ep_list], np.float64)
    if key_mode == "phi":
        if phi is None:
            raise ValueError("key_mode='phi' needs a Phi network")
        return PH.episode_returns(phi, ep_list, lam, device)
    if key_mode == "success_only":
        return np.zeros(len(ep_list))
    raise ValueError(key_mode)


def adapt_context(engine, family, pool, *, dz, sigma, lr, G, M, rounds, mu0=None, seed=0, key_mode="phi", phi=None, smooth_lam=0.0,
                  tol=0.01, split="train", shuffle=False, gamma=1.0, collect=False, record_chunks=False, on_round=None, cat="adapt", device="cpu"):
    """pool: adaptation task instances of `family` (never the evaluation instances). on_round(r, mu) is called with r=0 before any update
    (the warm start) and after each of the `rounds` updates. shuffle=True is the shuffled-advantage control (same samples, advantages permuted
    inside each group, so any improvement beyond it cannot come from the exploration noise alone)."""
    assert G % 2 == 0 and G >= 2 and M >= 1 and len(pool) >= 1
    rng, srng = np.random.default_rng(seed), np.random.default_rng(seed + 777)
    mu = torch.nn.Parameter(torch.zeros(dz) if mu0 is None else mu0.detach().cpu().clone().float())
    opt = torch.optim.Adam([mu], lr=lr)
    res, ctr = InnerResult(mu=mu.detach().clone()), 0
    if on_round is not None:
        on_round(0, mu.detach().clone())
    for r in range(1, rounds + 1):
        jobs, eps_groups = [], []
        for m in range(M):
            task = pool[int(rng.integers(len(pool)))]
            e = torch.randn(G // 2, dz, generator=torch.Generator().manual_seed(int(rng.integers(1 << 30))))
            eps = torch.cat([e, -e])
            eps_groups.append(eps)
            for i in range(G):
                ctr += 1
                z = (mu.detach() + sigma * eps[i]).numpy().astype(np.float32)
                jobs.append(Job(family, task, seed=int((seed * 1_000_003 + ctr) % (2 ** 31)), z=z, gamma=gamma, split=split,
                                record_chunks=record_chunks, tag=(r, m, i)))
        eps_all = engine.run(jobs, cat)
        res.n_episodes += len(jobs)
        rets = episode_returns_for_key(eps_all, key_mode, phi, smooth_lam, device)
        grad, ties, succ_all = torch.zeros(dz), 0.0, []
        for m in range(M):
            sl = slice(m * G, (m + 1) * G)
            grp, S = eps_all[sl], [e.success for e in eps_all[sl]]
            A = centered_ranks(S, rets[sl], tol)
            ties += float(np.all(A == 0)) / M
            if shuffle:
                A = srng.permutation(A)
            grad += (torch.tensor(A, dtype=torch.float32)[:, None] * eps_groups[m]).sum(0)
            succ_all += S
            if collect:
                res.groups.append((r, m, grp))
        grad = grad / (M * G * sigma)
        opt.zero_grad(); mu.grad = -grad; opt.step()
        res.stats.append(dict(round=r, succ=float(np.mean(succ_all)), ret=float(np.mean(rets)), grad_norm=float(grad.norm()),
                              mu_norm=float(mu.detach().norm()), tie_frac=ties))
        if on_round is not None:
            on_round(r, mu.detach().clone())
    res.mu = mu.detach().clone()
    return res
