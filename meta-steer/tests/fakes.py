"""Test doubles: a scripted fake simulator (no Meta-World) and a synthetic episode engine with a known optimum, so learning logic can be tested fast."""
import numpy as np, torch
from metasteer.components import Components
from metasteer.envs.rollout import Episode
from metasteer.models import flow as F, gate as GT, proposer as PH, proxy as PX

FAMS = ["reach-v3", "push-v3", "door-open-v3", "drawer-close-v3", "window-open-v3", "button-press-v3", "sweep-v3"]


class FakeVec:
    """Scripted simulator: obs[0:4] integrates the actions; goal slot fixed; task (an int k) succeeds from step k on; reward = -||hand - goal||."""
    def __init__(self, n_slots=4):
        self.n_slots, self.st = n_slots, {}

    def reset(self, items):
        out = {}
        for slot, split, family, task, seed in items:
            o = np.zeros(39, np.float32); o[36:39] = (0.1, 0.8, 0.2); o[4:7] = (0.0, 0.6, 0.02)
            self.st[slot] = dict(t=0, task=int(task), obs=o, family=family, split=split); out[slot] = o.copy()
        return out

    def step(self, items):
        out = {}
        for slot, a in items:
            s = self.st[slot]; s["t"] += 1; o = s["obs"].copy(); o[0:3] = np.clip(o[0:3] + 0.02 * a[:3], -1, 1); o[3] = a[3]; s["obs"] = o
            out[slot] = (o.copy(), float(-np.linalg.norm(o[0:3] - o[36:39])), s["t"] >= s["task"])
        return out

    def close(self):
        pass


def tiny_nets(dz=4, h=8, names=None, seed=0):
    torch.manual_seed(seed)
    names = names or FAMS[:3]
    base = F.FlowNet(32, 2, h).eval(); proxy = PX.LatentFlowNet(dz, 32, 2, h).eval()
    for m in (base, proxy):
        for p in m.parameters():
            p.requires_grad_(False)
    bank = PX.ContextBank(torch.randn(len(names), dz), list(names), 1.0)
    nrm = F.Normalizer(np.random.default_rng(0).standard_normal((100, 39)).astype(np.float32))
    return base, proxy, bank, nrm


class SynthEngine:
    """Synthetic episodes with a known structure. Each family f has an optimal context z*_f = bank vector of a fixed PARTNER family (never f itself nor its stem
    siblings). Quality q = -||z - z*_f|| (z=None -> zeros). obj1's final position moves toward the goal with sigmoid(q + offset), the dense return is monotone in
    that, success iff q > thr. The initial observation encodes the family (so a gate can learn the family -> context map)."""
    def __init__(self, bank, partner, ledger=None, noise=0.02, seed=0, thr=-0.3):
        self.bank, self.partner, self.ledger, self.noise, self.thr = bank, partner, ledger, noise, thr
        self.rng = np.random.default_rng(seed); self.calls = []; self.heldout_token = None
        self.fam_idx = {f: i for i, f in enumerate(FAMS)}

    def authorize_heldout(self, token):
        self.heldout_token = token

    def _obs0(self, family):
        o = np.zeros(39, np.float32); k = self.fam_idx.get(family, 0)
        o[0:3] = (0.0, 0.4, 0.2); o[3] = 1.0; o[4:7] = (0.05 * k, 0.6, 0.02); o[36:39] = (0.1 * k, 0.9, 0.02); return o

    def run(self, jobs, cat="rollout"):
        if self.ledger is not None:
            self.ledger.add(cat, len(jobs))
        self.calls.append((cat, [j.family for j in jobs]))
        out = []
        for j in jobs:
            zs = self.bank.vectors()[self.partner[j.family]].numpy()
            z = np.zeros_like(zs) if j.z is None else np.asarray(j.z)
            q = -float(np.linalg.norm(z - zs)) + self.noise * self.rng.standard_normal()
            o0 = self._obs0(j.family); oT = o0.copy(); w = 1 / (1 + np.exp(-(q + 1.0) * 4))
            oT[4:7] = o0[4:7] + w * (o0[36:39] - o0[4:7]); oT[0:3] = oT[4:7]
            T = 5; O = np.stack([o0] + [o0 + (oT - o0) * (i + 1) / T for i in range(T)]).astype(np.float32); A = self.rng.uniform(-1, 1, (T, 4)).astype(np.float32)
            succ = float(q > self.thr)
            chunks = None
            if j.record_chunks:                                           # mimic RolloutEngine: [(obs_n (39,), chunk (h*4,), z or None)] per replan
                chunks = [(torch.from_numpy(self.rng.standard_normal(39).astype(np.float32)), torch.from_numpy(np.clip(self.rng.standard_normal(32), -1, 1).astype(np.float32)),
                           None if j.z is None else np.array(j.z, np.float32)) for _ in range(2)]
            out.append(Episode(j, succ, T - 1 if succ else -1, float(1000 * w), O, A, np.full(T, 1000 * w / T, np.float32), chunks))
        return out


def make_comp(cfg, names=None, dz=4, device="cpu", with_phi=True, with_gate=True, seed=0, ledger=None, partner=None):
    base, proxy, bank, nrm = tiny_nets(dz, cfg.policy.chunk_h, names, seed)
    partner = partner or {f: 1 + (i % len(bank.names)) for i, f in enumerate(FAMS)}
    comp = Components(cfg=cfg, device=torch.device(device), base=base, norm=nrm, proxy=proxy, bank=bank)
    comp.phi = PH.PhiNet(cfg.phi.hidden, cfg.phi.depth).eval() if with_phi else None
    comp.gate = GT.Gate(len(bank.names), cfg.gate.hidden).eval() if with_gate else None
    comp.vec = FakeVec(); comp.engine = SynthEngine(bank, partner, ledger)
    return comp, partner
