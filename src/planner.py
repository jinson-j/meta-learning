"""Learned context-selection planner and the observation-derived outcome features it uses."""

import numpy as np, torch, torch.nn as nn

NOUT = 6
SC = lambda o: o[..., :5].mean(-1) + 3 * o[..., 5]


def outcome(o, succ):
    hand, ent, goal, gr = o[:, 0:3], o[:, 4:7], o[:, 36:39], o[:, 3]
    dhe = np.linalg.norm(hand - ent, axis=1)
    deg = np.linalg.norm(ent - goal, axis=1)
    sr = np.clip(1 - dhe.min() / max(dhe[0], 1e-6), 0, 1)
    sl = np.clip((ent[:, 2] - ent[0, 2]).max() / 0.10, 0, 1)
    sg = np.clip(1 - deg.min() / max(deg[0], 1e-6), 0, 1)
    held = (
        (np.linalg.norm(hand[:, :2] - ent[:, :2], axis=1) < 0.03)
        & (hand[:, 2] - ent[:, 2] < 0.09)
        & ((ent[:, 2] - ent[0, 2]) > 0.03)
        & (gr < 0.9)
    )
    sh = np.clip(held.sum() / 20, 0, 1)
    sc = np.clip(1 - deg[held].min() / max(deg[0], 1e-6), 0, 1) if held.any() else 0.0
    return np.array([sr, sl, sg, sh, sc, float(succ)], np.float32)


def context_vectors(E, rms):
    CV = torch.cat([E / rms, torch.zeros(1, E.shape[1])], 0).detach().float()
    return torch.cat([CV, torch.cat([torch.zeros(len(E)), torch.ones(1)])[:, None]], 1)


class Planner(nn.Module):
    def __init__(s, CV, h=64):
        super().__init__()
        s.register_buffer("CV", CV)
        s.nc = len(CV)
        s.pair = nn.Sequential(
            nn.Linear(CV.shape[1] + NOUT, h), nn.ReLU(), nn.Linear(h, h)
        )
        s.task = nn.Sequential(
            nn.Linear(h + 39 + 1, 128), nn.ReLU(), nn.Linear(128, 64)
        )
        s.val = nn.Sequential(
            nn.Linear(64 + CV.shape[1], 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, NOUT),
        )

    def forward(s, x0n, hc, ho):
        k = len(hc)
        pooled = (
            s.pair(torch.cat([s.CV[hc], ho], -1)).mean(0)
            if k
            else torch.zeros(s.pair[-1].out_features)
        )
        z = s.task(torch.cat([pooled, x0n, torch.tensor([k / 10.0])]))
        return torch.sigmoid(s.val(torch.cat([z.expand(s.nc, -1), s.CV], -1)))


def train_planner(CV, X0n, Tt, tr, seed, steps=3000):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Planner(CV)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    nc = len(CV)
    for _ in range(steps):
        loss = 0.0
        for _ in range(8):
            f = tr[rng.integers(len(tr))]
            k = rng.integers(0, 11)
            hc = torch.from_numpy(rng.integers(0, nc, k))
            hj = torch.from_numpy(rng.integers(0, 2, k))
            ho = Tt[f][hc, hj] if k else torch.zeros(0, NOUT)
            loss = loss + ((m(X0n[f], hc, ho) - Tt[f].mean(1)) ** 2).mean()
        opt.zero_grad()
        (loss / 8).backward()
        opt.step()
    m.eval()
    return m


def acquire(ens, x0n, hc, ho, tried, beta=1.0, rep_pen=0.5):
    with torch.no_grad():
        P = torch.stack(
            [
                m(
                    x0n,
                    torch.tensor(hc, dtype=torch.long),
                    torch.stack(ho) if ho else torch.zeros(0, NOUT),
                )
                for m in ens
            ]
        )
    s = SC(P)
    return int(
        torch.argmax(
            s.mean(0) + beta * s.std(0) - rep_pen * torch.from_numpy(tried).float()
        )
    )


def recommend(ens, x0n, hc, ho):
    with torch.no_grad():
        P = torch.stack(
            [m(x0n, torch.tensor(hc, dtype=torch.long), torch.stack(ho)) for m in ens]
        )
    return int(torch.argmax(SC(P).mean(0)))
