"""Latent-conditioned steering proxy (CAVIA-style context). One shared flow net f(obs, x, t; z) over action chunks; z = 0 is the null context.
Concepts: CAVIA (adapt only context parameters at test time, weights frozen), classifier-free guidance (null context by context dropout; the steering
term is f(z) - f(0), the same difference form as PPS), auto-decoder per-family contexts (learned embedding table).
Ours: the steering channel of the test-time loop; the per-family bank is replaced by learned family contexts z_k, and the inner loop adapts z only."""
import torch, torch.nn as nn
from msteer import flow
from msteer.flow import H, ACT_DIM, OBS_DIM, t_embed

class LatentFlowNet(nn.Module):
    def __init__(self, dz=16, hidden=256, depth=3, h=H):
        super().__init__()
        self.h, self.dz = h, dz; d, layers = OBS_DIM + h * ACT_DIM + 64 + dz, []
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]; d = hidden
        layers += [nn.Linear(d, h * ACT_DIM)]
        self.f = nn.Sequential(*layers)
    def forward(self, obs_n, x, t, z):          # z (B, dz)
        return self.f(torch.cat([obs_n, x, t_embed(t), z], -1))

def make_extra_v_latent(net, z, gamma):
    """extra_v(x, t, obs_n) = gamma * (f(z) - f(0)). z is copied: later changes to the caller's tensor do not affect the closure."""
    z = z.detach().clone().float().reshape(1, -1); z0 = torch.zeros_like(z); net.eval()
    def f(x, t, obs_n):
        with torch.no_grad():
            B = len(obs_n)
            return gamma * (net(obs_n, x, t, z.expand(B, -1)) - net(obs_n, x, t, z0.expand(B, -1)))
    return f

def fm_loss_z(net, obs_n, chunk, z):
    x1 = chunk; x0 = torch.randn_like(x1); t = torch.rand(len(x1))
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    return ((net(obs_n, xt, t, z) - (x1 - x0)) ** 2).mean()
