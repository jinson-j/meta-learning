"""Batched episode engine: many episodes run concurrently in simulator workers while the policy is evaluated in ONE batched call on `device`.

Each episode ("job") carries its own steering context z (or None = unsteered), seed and stopping rule. Per-job randomness (the Euler-start noise) comes
from a CPU generator seeded with the job seed, drawn once per replan, so an episode's trajectory does not depend on which other jobs share the batch
(up to floating-point batch-composition effects on the device). Replanning cadence follows the research testbed: a chunk of `chunk_h` actions is
sampled, the first `exec_len` are executed, then the policy replans."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
import torch
from metasteer.data import heldout
from metasteer.data.splits import HELDOUT_NAMES
from metasteer.models.flow import ACT_DIM, sample_steered


@dataclass
class Job:
    family: str
    task: Any
    seed: int
    z: Optional[np.ndarray] = None          # steering context (dz,); None = unsteered base policy
    gamma: float = 1.0
    split: str = "train"                    # "test" only for the guarded real held-out families
    stop_after_success: Optional[int] = None  # None: run the full horizon; k: stop k steps after the first success
    record_chunks: bool = False
    tag: Any = None


@dataclass
class Episode:
    job: Job
    success: float                          # 1.0 if info["success"] > 0 at any step
    t_success: int                          # step index of first success, -1 if none
    dense: float                            # sum of the env's dense reward
    obs: np.ndarray                         # (T+1, 39)  includes the initial observation
    act: np.ndarray                         # (T, 4)     executed actions
    rew: np.ndarray                         # (T,)
    chunks: Optional[list] = None           # [(obs_n (39,), chunk (h*4,), z or None)] one per replan, if job.record_chunks


class _Run:
    __slots__ = ("ji", "job", "obs", "gen", "q", "O", "A", "R", "succ", "tsucc", "dense", "chunks")

    def __init__(self, ji, job, obs):
        self.ji, self.job, self.obs = ji, job, obs
        self.gen = torch.Generator().manual_seed(int(job.seed))
        self.q, self.O, self.A, self.R = [], [obs], [], []
        self.succ, self.tsucc, self.dense = 0, -1, 0.0
        self.chunks = [] if job.record_chunks else None


class RolloutEngine:
    def __init__(self, vec, base, proxy, norm, device, *, horizon=200, chunk_h=8, exec_len=4, euler_steps=10, ledger=None):
        self.vec, self.base, self.proxy, self.norm, self.device = vec, base, proxy, norm, torch.device(device)
        self.horizon, self.h, self.exec_len, self.K, self.ledger = horizon, chunk_h, exec_len, euler_steps, ledger
        self.dz = proxy.dz if proxy is not None else 0
        self.heldout_token = None
        self.base.eval()
        if proxy is not None:
            self.proxy.eval()

    def authorize_heldout(self, token):
        self.heldout_token = heldout.require(token)

    def _check_access(self, jobs):
        for j in jobs:
            if j.split == "test" or j.family in HELDOUT_NAMES:
                heldout.require(self.heldout_token)
            if j.z is not None and (self.proxy is None or len(j.z) != self.dz):
                raise ValueError("job context does not match the proxy's context dimension")

    @torch.no_grad()
    def _plan(self, runs):
        B, dev = len(runs), self.device
        obs_n = torch.from_numpy(self.norm(np.stack([r.obs for r in runs]).astype(np.float32))).to(dev)
        x0 = torch.cat([torch.randn(1, self.h * ACT_DIM, generator=r.gen) for r in runs], 0).to(dev)
        steered = [r.job.z is not None for r in runs]
        z = gamma = None
        if self.proxy is not None and any(steered):
            z = torch.stack([torch.as_tensor(r.job.z, dtype=torch.float32) if s else torch.zeros(self.dz) for r, s in zip(runs, steered)]).to(dev)
            gamma = torch.tensor([r.job.gamma if s else 0.0 for r, s in zip(runs, steered)], dtype=torch.float32, device=dev)
        ch = sample_steered(self.base, obs_n, x0, self.K, proxy=self.proxy, z=z, gamma=gamma).reshape(B, self.h, ACT_DIM).cpu().numpy()
        for i, r in enumerate(runs):
            if r.chunks is not None:
                r.chunks.append((obs_n[i].cpu().clone(), torch.from_numpy(ch[i].reshape(-1)).clone(), None if r.job.z is None else np.array(r.job.z, np.float32)))
            r.q = list(ch[i][: self.exec_len])

    def run(self, jobs, cat="rollout"):
        """Run all jobs; returns Episodes in the order of `jobs`."""
        jobs = list(jobs)
        self._check_access(jobs)
        if self.ledger is not None:
            self.ledger.add(cat, len(jobs))
        out = [None] * len(jobs)
        n_slots = min(len(jobs), self.vec.n_slots)
        pending, free, active = deque(range(len(jobs))), deque(range(n_slots)), {}
        while pending or active:
            starts = []
            while pending and free:
                starts.append((free.popleft(), pending.popleft()))
            if starts:
                obs0 = self.vec.reset([(s, jobs[ji].split, jobs[ji].family, jobs[ji].task, int(jobs[ji].seed % 100000)) for s, ji in starts])
                for s, ji in starts:
                    active[s] = _Run(ji, jobs[ji], obs0[s])
            need = [s for s, r in active.items() if not r.q]
            if need:
                self._plan([active[s] for s in need])
            acts = {s: np.clip(r.q.pop(0), -1, 1).astype(np.float32) for s, r in active.items()}
            res = self.vec.step(list(acts.items()))
            done = []
            for s, a in acts.items():
                r = active[s]
                obs, rew, succ = res[s]
                t = len(r.A)                                    # index of the step just taken
                r.A.append(a); r.R.append(rew); r.O.append(obs); r.obs = obs; r.dense += rew
                if succ and not r.succ:
                    r.succ, r.tsucc = 1, t
                sas = r.job.stop_after_success
                if len(r.A) >= self.horizon or (sas is not None and r.succ and t - r.tsucc >= sas):
                    done.append(s)
            for s in done:
                r = active.pop(s)
                out[r.ji] = Episode(job=r.job, success=float(r.succ), t_success=r.tsucc, dense=float(r.dense), obs=np.stack(r.O),
                                    act=np.stack(r.A), rew=np.array(r.R, np.float32), chunks=r.chunks)
                free.append(s)
        return out
