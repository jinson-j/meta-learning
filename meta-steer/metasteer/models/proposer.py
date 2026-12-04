"""Learned reward proposer Phi over entity slots (potential-based shaping).

Concept: potential-based reward shaping (Ng, Harada & Russell 1999): r~_t = Phi(s_{t+1}) - Phi(s_t) leaves optimal policies unchanged, and the shaped
return of an episode TELESCOPES to Phi(s_T) - Phi(s_0). Ours: Phi is a small MLP on *entity-relative* features of the observation (hand / object(s) / goal
slots: relative vectors, distances, gripper), so it can transfer across families that share the slot structure; it is learned (a) by progress-ranking on
expert demos (training time only) and (b) in the outer meta-loop by ranking test-time episodes against their TRUE return. A FIXED smoothness term
(-lambda * mean_t ||a_t - a_{t-1}||^2, not learned) is added to the episode return.

Obs slots (39-d): hand [0:3], gripper [3], obj1 [4:7], obj2 [11:14] (all zeros when the task has no second object), goal [36:39]."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_FEATS = 3 * 6 + 6 + 1 + 3 + 3 + 1     # 6 relative vectors, 6 distances, gripper, hand pos, obj1 pos, has_obj2
_REL, _POS = 4.0, 2.0                      # fixed feature scales (metres -> O(1))


def entity_features(obs):
    """obs (..., 39) -> (..., N_FEATS). Differentiable; no NaN gradients at coincident entities (distances use sqrt(sum sq + eps))."""
    h, grip, o1, o2, g = obs[..., 0:3], obs[..., 3:4], obs[..., 4:7], obs[..., 11:14], obs[..., 36:39]
    has2 = (o2.abs().sum(-1, keepdim=True) > 1e-8).to(obs.dtype)
    rel = [o1 - h, g - o1, g - h, (o2 - h) * has2, (g - o2) * has2, (o2 - o1) * has2]
    dist = [((r ** 2).sum(-1, keepdim=True) + 1e-8).sqrt() * (has2 if i >= 3 else 1.0) for i, r in enumerate(rel)]
    return torch.cat([_REL * r for r in rel] + [_REL * d for d in dist] + [grip, _POS * h, _POS * o1, has2], -1)


class PhiNet(nn.Module):
    def __init__(self, hidden=128, depth=2):
        super().__init__()
        layers, d = [], N_FEATS
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(entity_features(obs)).squeeze(-1)


def smoothness(act):
    """mean_t ||a_t - a_{t-1}||^2 over the executed actions of one episode (0 for episodes shorter than 2 steps)."""
    act = np.asarray(act, np.float32)
    return 0.0 if len(act) < 2 else float((np.diff(act, axis=0) ** 2).sum(-1).mean())


def potential_return(phi, o0, oT, smooth, lam):
    """Telescoped shaped return of episodes: Phi(s_T) - Phi(s_0) - lam * smoothness. All inputs tensors (n,...)"""
    return phi(oT) - phi(o0) - lam * smooth


@torch.no_grad()
def episode_returns(phi, episodes, lam, device):
    """Potential returns (numpy, one per Episode) under the current Phi."""
    if not episodes:
        return np.zeros(0)
    phi.eval()
    o0 = torch.from_numpy(np.stack([e.obs[0] for e in episodes])).to(device)
    oT = torch.from_numpy(np.stack([e.obs[-1] for e in episodes])).to(device)
    sm = torch.tensor([smoothness(e.act) for e in episodes], dtype=torch.float32, device=device)
    return potential_return(phi, o0, oT, sm, lam).cpu().numpy().astype(np.float64)


def ranking_loss(D, succ, dense, tau=1.0, margin=0.5):
    """Pairwise logistic loss inside each group. D, succ, dense: (B, G) tensors. Pair (i, j) is ordered when i has strictly higher success, or equal
    success and a dense return higher by more than `margin`. Returns (loss, pair accuracy, n pairs)."""
    ds = succ[:, :, None] - succ[:, None, :]
    dd = dense[:, :, None] - dense[:, None, :]
    wins = (ds > 0) | ((ds == 0) & (dd > margin))
    diff = D[:, :, None] - D[:, None, :]
    n = wins.sum().clamp_min(1)
    loss = (F.softplus(-diff / tau) * wins).sum() / n
    acc = ((diff > 0) & wins).sum() / n
    return loss, acc, int(wins.sum())


class GroupBuffer:
    """Ring buffer of same-instance episode groups (uniform group size G): initial/final observation, smoothness, success, true dense return."""
    def __init__(self, capacity, G):
        self.cap, self.G, self.n, self.ptr = capacity, G, 0, 0
        self.o0 = np.zeros((capacity, G, 39), np.float32); self.oT = np.zeros_like(self.o0)
        self.sm = np.zeros((capacity, G), np.float32); self.succ = np.zeros((capacity, G), np.float32); self.dense = np.zeros((capacity, G), np.float32)

    def __len__(self):
        return self.n

    def add(self, episodes):
        assert len(episodes) == self.G, f"group size {len(episodes)} != {self.G}"
        i = self.ptr
        self.o0[i] = np.stack([e.obs[0] for e in episodes]); self.oT[i] = np.stack([e.obs[-1] for e in episodes])
        self.sm[i] = [smoothness(e.act) for e in episodes]; self.succ[i] = [e.success for e in episodes]; self.dense[i] = [e.dense for e in episodes]
        self.ptr = (self.ptr + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, k, rng, device):
        idx = rng.integers(0, self.n, size=min(k, self.n))
        t = lambda a: torch.from_numpy(a[idx]).to(device)
        return t(self.o0), t(self.oT), t(self.sm), t(self.succ), t(self.dense)

    def state(self):
        return dict(o0=self.o0[:self.n], oT=self.oT[:self.n], sm=self.sm[:self.n], succ=self.succ[:self.n], dense=self.dense[:self.n], ptr=self.ptr)

    def load(self, s):
        n = len(s["o0"]); assert n <= self.cap and s["o0"].shape[1] == self.G
        for k in ("o0", "oT", "sm", "succ", "dense"):
            getattr(self, k)[:n] = s[k]
        self.n, self.ptr = n, int(s["ptr"]) % self.cap


def phi_update(phi, opt, buf, rng, device, steps, batch_groups, lam, tau, margin):
    """`steps` minibatch steps of the ranking loss on random groups. Returns mean loss / accuracy over the steps (None if the buffer is empty)."""
    if len(buf) == 0:
        return None
    phi.train()
    L, A = [], []
    for _ in range(steps):
        o0, oT, sm, succ, dense = buf.sample(batch_groups, rng, device)
        D = potential_return(phi, o0, oT, sm, lam)
        loss, acc, npairs = ranking_loss(D, succ, dense, tau, margin)
        if npairs == 0:
            continue
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(phi.parameters(), 5.0); opt.step()
        L.append(float(loss.detach())); A.append(float(acc))
    phi.eval()
    return None if not L else dict(loss=float(np.mean(L)), acc=float(np.mean(A)), steps=len(L))


def demo_progress_pairs(demos, rng, n, min_gap):
    """Sample (earlier, later) step-index pairs inside expert demos, before each episode's first success: the later state is further along the task.
    demos: dict with 'ep' and 'succ_step' (global index of each episode's success step, per step) and 'train' bool mask. Returns index arrays (i, j)."""
    ep, succ_step = demos["ep"], demos["succ_step"]
    idx_all = np.arange(len(ep))
    elig = idx_all[(idx_all + min_gap <= succ_step) & demos["use"]]
    if len(elig) == 0:
        raise ValueError("no demo steps eligible for progress pairs (episodes too short for min_gap?)")
    i = elig[rng.integers(0, len(elig), n)]
    span = succ_step[i] - i - min_gap + 1                 # j in [i+min_gap, succ_step]
    j = i + min_gap + (rng.random(n) * span).astype(np.int64)
    return i, j


def save_phi(path, phi, hidden, depth, extra=None):
    d = dict(net=phi.state_dict(), hidden=hidden, depth=depth)
    if extra:
        d.update(extra)
    torch.save(d, path)


def load_phi(path, device="cpu"):
    c = torch.load(path, map_location="cpu", weights_only=False)
    phi = PhiNet(c["hidden"], c["depth"])
    phi.load_state_dict(c["net"])
    return phi.to(device).eval()


@torch.no_grad()
def rank_acc_on_groups(phi, groups, lam, margin, device):
    """Pair accuracy of the potential return vs the TRUE key (success, dense) over lists of same-instance Episode groups (uniform size). None if no ordered pair."""
    if not groups:
        return None
    phi.eval()
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(device)
    o0, oT = t([[e.obs[0] for e in g] for g in groups]), t([[e.obs[-1] for e in g] for g in groups])
    sm, succ, dense = t([[smoothness(e.act) for e in g] for g in groups]), t([[e.success for e in g] for g in groups]), t([[e.dense for e in g] for g in groups])
    loss, acc, n = ranking_loss(potential_return(phi, o0, oT, sm, lam), succ, dense, 1.0, margin)
    return None if n == 0 else float(acc)
