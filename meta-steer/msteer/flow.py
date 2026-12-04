"""Conditional flow-matching policy over action chunks (state obs, no task id).
Concept: flow matching / diffusion-policy style chunked action generation. Ours: a small MLP whose only job is to be a competent frozen
explorer for the test-time loop; `sample` takes an optional extra-velocity hook so steering (steer.py) plugs into the Euler loop."""
import math, numpy as np, torch, torch.nn as nn
import os; torch.set_num_threads(int(os.environ.get("MS_THREADS", "2")))
H, EXEC = 8, 4          # chunk length, actions executed before replanning
OBS_DIM, ACT_DIM = 39, 4

def t_embed(t, dim=64):
    f = torch.exp(torch.arange(dim // 2, dtype=torch.float32) * (-math.log(1e4) / (dim // 2 - 1)))
    a = t[:, None] * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)

class FlowNet(nn.Module):
    def __init__(self, hidden=512, depth=3, h=H):
        super().__init__()
        self.h = h; d_in = OBS_DIM + h * ACT_DIM + 64
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]; d = hidden
        layers += [nn.Linear(d, h * ACT_DIM)]
        self.f = nn.Sequential(*layers)
    def forward(self, obs_n, x, t):          # obs_n (B,39) normalised; x (B,h*4); t (B,)
        return self.f(torch.cat([obs_n, x, t_embed(t)], -1))

class Normalizer:
    def __init__(self, obs=None):
        if obs is not None:
            self.mu = obs.mean(0).astype(np.float32); self.sd = np.maximum(obs.std(0), 1e-2).astype(np.float32)
    def __call__(self, o):
        return (o - self.mu) / self.sd
    def state(self): return dict(mu=self.mu, sd=self.sd)
    @staticmethod
    def from_state(s):
        n = Normalizer(); n.mu, n.sd = s["mu"], s["sd"]; return n

def make_chunks(act, ep, h=H):
    """chunk[i] = labels a[i:i+h] within the same episode, padded by repeating the episode's last label."""
    N = len(act); out = np.empty((N, h, ACT_DIM), np.float32)
    end = np.empty(N, np.int64)
    # index of last step of the episode each step belongs to
    change = np.flatnonzero(np.diff(ep, prepend=-1) != 0)
    bounds = np.append(change, N)
    for s, e in zip(bounds[:-1], bounds[1:]):
        end[s:e] = e - 1
    for k in range(h):
        idx = np.minimum(np.arange(N) + k, end)
        out[:, k] = act[idx]
    return out.reshape(N, h * ACT_DIM)

def fm_loss(net, obs_n, chunk, w=None):
    x1 = chunk; x0 = torch.randn_like(x1)
    t = torch.rand(len(x1))
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    v = net(obs_n, xt, t)
    l = ((v - (x1 - x0)) ** 2).mean(-1)
    return (l * w).sum() / w.sum() if w is not None else l.mean()

@torch.no_grad()
def sample(net, obs_n, K=10, x0=None, extra_v=None):
    """Euler integration of the flow from noise to an action chunk. extra_v(x, t, obs_n) -> added velocity (steering hook)."""
    B = len(obs_n); x = torch.randn(B, net.h * ACT_DIM) if x0 is None else x0
    for k in range(K):
        t = torch.full((B,), k / K)
        v = net(obs_n, x, t)
        if extra_v is not None: v = v + extra_v(x, t, obs_n)
        x = x + v / K
    return x.clamp(-1, 1)

class FlowPolicy:
    """.reset()/.act(obs) wrapper; replans every EXEC steps."""
    def __init__(self, net, norm, K=10, extra_v_fn=None, seed=0, act_noise=0.0, episode_bias=0.0):
        self.net, self.norm, self.K, self.extra_v_fn, self.act_noise, self.episode_bias = net.eval(), norm, K, extra_v_fn, act_noise, episode_bias; self.bias = np.zeros(ACT_DIM, np.float32)   # act_noise: exploration noise added to the planned chunk (0 = off, the default for every earlier result)
        self.q = []; self.g = torch.Generator().manual_seed(seed); self.log = []   # log: (obs_n, full chunk) at every replanning step
    def reset(self):
        self.q = []; self.log = []
        if self.episode_bias > 0: self.bias = (self.episode_bias * torch.randn(ACT_DIM, generator=self.g)).numpy().astype(np.float32)   # one random offset for the whole episode (coherent exploration)
    def act(self, obs):
        if not self.q:
            o = torch.from_numpy(self.norm(obs))[None]
            x0 = torch.randn(1, self.net.h * ACT_DIM, generator=self.g)
            ch = sample(self.net, o, self.K, x0=x0, extra_v=self.extra_v_fn).reshape(self.net.h, ACT_DIM).numpy()
            if self.act_noise > 0:      # logged chunk below is the noisy chunk actually executed, so the fit target matches the behaviour
                ch = np.clip(ch + self.act_noise * torch.randn(ch.shape, generator=self.g).numpy(), -1, 1).astype(np.float32)
            if self.episode_bias > 0: ch = np.clip(ch + self.bias[None, :], -1, 1).astype(np.float32)
            self.log.append((o[0].clone(), torch.from_numpy(ch.reshape(-1)).clone()))
            self.q = list(ch[:EXEC])
        return self.q.pop(0)
