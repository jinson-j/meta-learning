"""FiLM-conditioned latent steering net (section O). Same interface as latent.LatentFlowNet (forward(obs_n, x, t, z), .dz, .h).
z enters the input (as before) AND modulates every hidden layer: h <- h * (1 + A_l z) + B_l z, with A_l, B_l linear and bias-free, so z = 0 is exactly
the unmodulated net (the null context of classifier-free-style steering keeps its meaning).
Concept: FiLM (Perez et al. 2018). Ours: using multiplicative context modulation to raise the context's control authority over the proxy, which
sections E3 / K / I-N identified as the limit (a concatenated context is easy for the net to ignore when the observation already identifies the task)."""
import torch, torch.nn as nn
from msteer.flow import H, ACT_DIM, OBS_DIM, t_embed

class LatentFiLMNet(nn.Module):
    def __init__(self, dz=16, hidden=256, depth=3, h=H):
        super().__init__()
        self.h, self.dz = h, dz; d = OBS_DIM + h * ACT_DIM + 64 + dz
        self.lin = nn.ModuleList(); self.A = nn.ModuleList(); self.B = nn.ModuleList()
        for _ in range(depth):
            self.lin.append(nn.Linear(d, hidden)); self.A.append(nn.Linear(dz, hidden, bias=False)); self.B.append(nn.Linear(dz, hidden, bias=False)); d = hidden
        self.out = nn.Linear(d, h * ACT_DIM)
    def forward(self, obs_n, x, t, z):
        u = torch.cat([obs_n, x, t_embed(t), z], -1)
        for lin, A, B in zip(self.lin, self.A, self.B):
            u = nn.functional.silu(lin(u) * (1 + A(z)) + B(z))
        return self.out(u)
