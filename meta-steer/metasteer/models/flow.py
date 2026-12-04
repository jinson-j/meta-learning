"""Conditional flow-matching policy over action chunks (state obs, no task id) and the steered Euler sampler.

Concepts: flow matching / diffusion-policy style chunked action generation (x_t = (1-t) x0 + t x1, regress v = x1 - x0, integrate with Euler);
Proxy Policy Steering (PPS): add `gamma * (v_task - v_ref)` to the base velocity inside the denoising loop. Ours: v_task - v_ref is realised by ONE
shared latent-conditioned proxy, f(obs, x, t; z) - f(obs, x, t; 0), whose context z is what the test-time loop adapts (see models/proxy.py)."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn

OBS_DIM, ACT_DIM = 39, 4


def t_embed(t, dim=64):
    f = torch.exp(torch.arange(dim // 2, dtype=torch.float32, device=t.device) * (-math.log(1e4) / (dim // 2 - 1)))
    a = t[:, None] * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class FlowNet(nn.Module):
    """Velocity field v(obs_n, x_t, t). obs_n (B,39) normalised; x_t (B, h*4); t (B,). State-dict layout matches the research testbed."""
    def __init__(self, hidden=512, depth=3, h=8):
        super().__init__()
        self.h = h
        d, layers = OBS_DIM + h * ACT_DIM + 64, []
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, h * ACT_DIM)]
        self.f = nn.Sequential(*layers)

    def forward(self, obs_n, x, t):
        return self.f(torch.cat([obs_n, x, t_embed(t)], -1))


class Normalizer:
    """Observation standardiser (numpy, CPU: observations arrive from the simulator as numpy)."""
    def __init__(self, obs=None):
        if obs is not None:
            self.mu = obs.mean(0).astype(np.float32)
            self.sd = np.maximum(obs.std(0), 1e-2).astype(np.float32)

    def __call__(self, o):
        return ((o - self.mu) / self.sd).astype(np.float32)

    def state(self):
        return dict(mu=self.mu, sd=self.sd)

    @staticmethod
    def from_state(s):
        n = Normalizer()
        n.mu, n.sd = np.asarray(s["mu"], np.float32), np.asarray(s["sd"], np.float32)
        return n


def make_chunks(act, ep, h=8):
    """chunk[i] = labels act[i:i+h] within the same episode, padded by repeating the episode's last label. Returns (N, h*4)."""
    N = len(act)
    out = np.empty((N, h, ACT_DIM), np.float32)
    end = np.empty(N, np.int64)
    change = np.nonzero(np.diff(ep, prepend=-1) != 0)[0]
    bounds = np.append(change, N)
    for s, e in zip(bounds[:-1], bounds[1:]):
        end[s:e] = e - 1
    for k in range(h):
        idx = np.minimum(np.arange(N) + k, end)
        out[:, k] = act[idx]
    return out.reshape(N, h * ACT_DIM)


def fm_loss(net, obs_n, chunk, w=None):
    """Flow-matching loss with the straight-line path; optional per-sample weights w."""
    x1 = chunk
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), device=x1.device)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    v = net(obs_n, xt, t)
    l = ((v - (x1 - x0)) ** 2).mean(-1)
    return (l * w).sum() / w.sum().clamp_min(1e-12) if w is not None else l.mean()


@torch.no_grad()
def sample_steered(base, obs_n, x0, K=10, proxy=None, z=None, gamma=None):
    """Euler integration of the flow from noise x0 to an action chunk, with PPS-style steering inside the loop:
         v = v_base + gamma_b * (f(obs, x, t; z_b) - f(obs, x, t; 0))     per batch row b.
    Rows whose context is exactly zero (or whose gamma is zero) receive EXACTLY zero steering (masked, not merely numerically small).
    proxy / z / gamma: pass None for unsteered sampling. z (B, dz), gamma (B,). Returns the chunk clamped to [-1, 1]."""
    x, B = x0, len(obs_n)
    steer = proxy is not None and z is not None
    if steer:
        gamma = torch.as_tensor(gamma, dtype=torch.float32, device=x.device).reshape(-1)
        if gamma.numel() == 1:
            gamma = gamma.expand(B)
        nz = ((z != 0).any(-1) & (gamma != 0)).float()[:, None]       # (B,1): rows that are actually steered
        coef = nz * gamma[:, None]
        z0 = torch.zeros_like(z)
        steer = bool(nz.any())
    for k in range(K):
        t = torch.full((B,), k / K, device=x.device)
        v = base(obs_n, x, t)
        if steer:
            v = v + coef * (proxy(obs_n, x, t, z) - proxy(obs_n, x, t, z0))
        x = x + v / K
    return x.clamp(-1, 1)


def save_base(path, net, norm, step, hidden, depth):
    torch.save(dict(net=net.state_dict(), norm=norm.state(), step=step, hidden=hidden, depth=depth, h=net.h), path)


def load_base(path, device="cpu", hidden=512, depth=3, h=8, freeze=True):
    """Also reads the research testbed's base.pt (no hidden/depth keys -> the given defaults)."""
    c = torch.load(path, map_location="cpu", weights_only=False)
    net = FlowNet(hidden=c.get("hidden", hidden), depth=c.get("depth", depth), h=c.get("h", h))
    net.load_state_dict(c["net"])
    net.to(device).eval()
    if freeze:
        for p in net.parameters():
            p.requires_grad_(False)
    return net, Normalizer.from_state(c["norm"])
