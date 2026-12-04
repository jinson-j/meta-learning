"""Learned gate over the context bank = warm start of the test-time inner loop.

Concept: PPS selects/trains a task proxy per task; here a gate reads a few UNSTEERED probe episodes of the new task and outputs a distribution over
{null context} + {bank contexts}. The warm-start mean is the weighted mixture of the bank vectors (or the argmax). It is trained in the meta-loop
from MEASURED scores of candidate contexts (listwise KL to softmax(score / T)), with the family's own context and same-stem contexts hidden, so it is
trained on the situation it will face at test time (an uncovered family).

Gate inputs use only observable quantities (no env dense reward, no task id)."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROBE_DIM = 39 + 7


def probe_features(episodes):
    """Summary of unsteered probe episodes: first episode's initial observation (39) + [max obj1 displacement, min hand-obj1 dist, final hand-obj1 dist,
    moved flag, mean gripper opening, success rate, max obj2 displacement]; distances/displacements scaled to O(1)."""
    o0 = episodes[0].obs[0].astype(np.float32)
    st = []
    for e in episodes:
        O = e.obs
        d = np.linalg.norm(O[:, 0:3] - O[:, 4:7], axis=1)
        disp1 = np.linalg.norm(O[:, 4:7] - O[0, 4:7], axis=1).max()
        disp2 = np.linalg.norm(O[:, 11:14] - O[0, 11:14], axis=1).max()
        st.append([4 * disp1, 4 * d.min(), 4 * d[-1], float(disp1 > 0.02), float(O[:, 3].mean()), e.success, 4 * disp2])
    return np.concatenate([o0, np.mean(st, 0).astype(np.float32)]).astype(np.float32)


class Gate(nn.Module):
    def __init__(self, n_bank, hidden=128):
        super().__init__()
        self.n_out = n_bank + 1                              # index 0 = null context
        self.net = nn.Sequential(nn.Linear(PROBE_DIM, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, self.n_out))

    def forward(self, feats, hidden_mask=None):
        """feats (B, PROBE_DIM); hidden_mask (B, n_out) bool, True = context unavailable. Returns logits with unavailable entries at -1e9."""
        lg = self.net(feats)
        return lg if hidden_mask is None else lg.masked_fill(hidden_mask, -1e9)

    @torch.no_grad()
    def warm_start(self, feats, vectors, hidden_mask=None, mode="mixture"):
        """feats (PROBE_DIM,) numpy; vectors (n_out, dz) = bank.vectors(). Returns (mu0 (dz,), weights (n_out,))."""
        self.eval()
        dev = vectors.device
        f = torch.from_numpy(np.asarray(feats, np.float32))[None].to(dev)
        m = None if hidden_mask is None else torch.as_tensor(hidden_mask, dtype=torch.bool, device=dev)[None]
        w = F.softmax(self(f, m), -1)[0]
        if mode == "argmax":
            w = F.one_hot(w.argmax(), self.n_out).float()
        return (w[:, None] * vectors).sum(0), w


def listwise_loss(logits, cand_idx, cand_valid, scores, temp):
    """KL(target || model) over each sample's candidate set. logits (B, n_out); cand_idx (B, C) long; cand_valid (B, C) bool; scores (B, C) float.
    target = softmax(scores / temp) over valid candidates; model = softmax of the logits restricted to the valid candidates."""
    lc = torch.gather(logits, 1, cand_idx).masked_fill(~cand_valid, -1e9)
    sc = scores.masked_fill(~cand_valid, -1e9)
    tgt = F.softmax(sc / temp, -1)
    logp = F.log_softmax(lc, -1)
    kl = (tgt * (torch.log(tgt.clamp_min(1e-12)) - logp) * cand_valid).sum(-1)
    top1 = (lc.argmax(-1) == sc.argmax(-1)).float().mean()
    return kl.mean(), top1


class GateBuffer:
    """Ring buffer of gate training samples: probe features, candidate indices into bank.vectors() rows (0 = null), their measured scores,
    and the unavailable-context mask used when the sample was produced."""
    def __init__(self, capacity, n_out, cmax):
        self.cap, self.n, self.ptr, self.cmax, self.n_out = capacity, 0, 0, cmax, n_out
        self.f = np.zeros((capacity, PROBE_DIM), np.float32); self.ci = np.zeros((capacity, cmax), np.int64)
        self.cv = np.zeros((capacity, cmax), bool); self.sc = np.zeros((capacity, cmax), np.float32)

    def __len__(self):
        return self.n

    def add(self, feats, cand_idx, scores):
        c = len(cand_idx); assert 1 <= c <= self.cmax
        i = self.ptr
        self.f[i] = feats; self.ci[i] = 0; self.cv[i] = False; self.sc[i] = 0
        self.ci[i, :c] = cand_idx; self.cv[i, :c] = True; self.sc[i, :c] = scores
        self.ptr = (self.ptr + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, k, rng, device):
        idx = rng.integers(0, self.n, size=min(k, self.n))
        return (torch.from_numpy(self.f[idx]).to(device), torch.from_numpy(self.ci[idx]).to(device),
                torch.from_numpy(self.cv[idx]).to(device), torch.from_numpy(self.sc[idx]).to(device))

    def state(self):
        return dict(f=self.f[:self.n], ci=self.ci[:self.n], cv=self.cv[:self.n], sc=self.sc[:self.n], ptr=self.ptr)

    def load(self, s):
        n = len(s["f"]); assert n <= self.cap and s["ci"].shape[1] == self.cmax
        self.f[:n], self.ci[:n], self.cv[:n], self.sc[:n] = s["f"], s["ci"], s["cv"], s["sc"]
        self.n, self.ptr = n, int(s["ptr"]) % self.cap


def gate_update(gate, opt, buf, rng, device, steps, batch, temp):
    if len(buf) == 0:
        return None
    gate.train(); L, T = [], []
    for _ in range(steps):
        f, ci, cv, sc = buf.sample(batch, rng, device)
        loss, top1 = listwise_loss(gate(f), ci, cv, sc, temp)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(gate.parameters(), 5.0); opt.step()
        L.append(float(loss.detach())); T.append(float(top1))
    gate.eval()
    return dict(loss=float(np.mean(L)), top1=float(np.mean(T)), steps=steps)


def save_gate(path, gate, hidden, extra=None):
    d = dict(net=gate.state_dict(), n_bank=gate.n_out - 1, hidden=hidden)
    if extra:
        d.update(extra)
    torch.save(d, path)


def load_gate(path, device="cpu", require_trained=False):
    c = torch.load(path, map_location="cpu", weights_only=False)
    if require_trained and not c.get("trained", False):
        raise ValueError(f"gate checkpoint {path} was never trained (meta-training made no gate update): its warm start would be random. "
                         f"Run meta-training first or evaluate with gate.enabled=false.")
    g = Gate(c["n_bank"], c["hidden"])
    g.load_state_dict(c["net"])
    return g.to(device).eval()
