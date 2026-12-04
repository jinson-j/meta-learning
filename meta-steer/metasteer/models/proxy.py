"""Latent-conditioned steering proxy and the context bank.

Concepts: CAVIA (adapt only a small context vector at test time; weights frozen), classifier-free guidance (z = 0 is the NULL context, learned by context
dropout, so f(z) - f(0) is a guidance-style difference; this is also exactly PPS's v_task - v_ref form), auto-decoder (DeepSDF) per-family learned context
embeddings.
Ours: ONE shared proxy f(obs, x, t; z) replaces PPS's per-task proxy networks; the bank is the table E of per-family contexts learned on demo families;
the test-time inner loop (learn/inner.py) searches z-space instead of updating proxy weights."""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
from metasteer.models.flow import OBS_DIM, ACT_DIM, t_embed


class LatentFlowNet(nn.Module):
    def __init__(self, dz=16, hidden=256, depth=3, h=8):
        super().__init__()
        self.h, self.dz = h, dz
        d, layers = OBS_DIM + h * ACT_DIM + 64 + dz, []
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, h * ACT_DIM)]
        self.f = nn.Sequential(*layers)

    def forward(self, obs_n, x, t, z):          # z (B, dz)
        return self.f(torch.cat([obs_n, x, t_embed(t), z], -1))


def fm_loss_z(net, obs_n, chunk, z, w=None):
    x1 = chunk
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), device=x1.device)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    l = ((net(obs_n, xt, t, z) - (x1 - x0)) ** 2).mean(-1)
    return (l * w).sum() / w.sum().clamp_min(1e-12) if w is not None else l.mean()


@dataclass
class ContextBank:
    """Per-family contexts E (K, dz) with their family names; `rms` = RMS over all entries (scale for sigma and the learning rate)."""
    E: torch.Tensor
    names: list
    rms: float

    @property
    def dz(self):
        return self.E.shape[1]

    def vectors(self):
        """(K+1, dz): row 0 is the null context, row k+1 is family names[k]."""
        return torch.cat([torch.zeros(1, self.dz, dtype=self.E.dtype, device=self.E.device), self.E], 0)

    def to(self, device):
        return ContextBank(self.E.to(device), list(self.names), self.rms)


def save_proxy(path, net, bank, hidden, depth, extra=None):
    d = dict(net=net.state_dict(), E=bank.E.detach().cpu(), names=list(bank.names), dz=bank.dz, hidden=hidden, depth=depth, rms=bank.rms)
    if extra:
        d.update(extra)
    torch.save(d, path)


def load_proxy(path, device="cpu", h=8, freeze=True):
    """Also reads the research testbed's latent*.pt files (no 'depth' key -> 3)."""
    c = torch.load(path, map_location="cpu", weights_only=False)
    net = LatentFlowNet(dz=c["dz"], hidden=c["hidden"], depth=c.get("depth", 3), h=h)
    net.load_state_dict(c["net"])
    net.to(device).eval()
    if freeze:
        for p in net.parameters():
            p.requires_grad_(False)
    return net, ContextBank(c["E"].float().to(device), list(c["names"]), float(c["rms"]))
