"""Evaluation protocol shared by the meta-loop's test phase, the reserve evaluation and the (guarded) real held-out evaluation.

For one family: 50 task instances = 20 fixed EVALUATION instances + 30 ADAPTATION instances (never overlapping).
  1. unsteered base success on the evaluation instances                                  ("base")
  2. gate warm start from `n_probe` unsteered probe episodes on adaptation instances    (round 0; zero vector if the gate is off)
  3. context-space inner loop on the adaptation instances; at each checkpoint round the CURRENT mean context is evaluated on the evaluation instances
Budget accounting: episodes_used = probe episodes + adaptation episodes (rounds * M * G). Evaluation episodes are measurement, not budget.
At test time the inner loop ranks episodes by (success, learned-potential return) - the env's dense reward is never used (key_mode 'phi'), or by
success only ('success_only')."""
from __future__ import annotations
import numpy as np
import torch
from metasteer.data.splits import stem
from metasteer.envs import meta_world
from metasteer.envs.rollout import Job
from metasteer.learn import inner as IN
from metasteer.models import gate as GT


def hidden_mask_for(family, bank_names, mask_mode, same_stem=True):
    """(K+1,) bool, True = context hidden from the gate. mask_mode 'meta': hide the family's own context and (optionally) every same-stem family's - used for
    pool/reserve families so they behave as UNCOVERED. 'none': nothing hidden - used for the real held-out families, which are not in the bank."""
    m = np.zeros(len(bank_names) + 1, bool)
    if mask_mode == "none":
        return m
    if mask_mode != "meta":
        raise ValueError(mask_mode)
    for k, n in enumerate(bank_names):
        if n == family or (same_stem and stem(n) == stem(family)):
            m[k + 1] = True
    return m


def evaluate_context(engine, family, ev_tasks, mu, gamma, split="train"):
    """Per-instance success (np array) of context mu (None = unsteered) on the evaluation instances; stops at first success."""
    z = None if mu is None else mu.detach().cpu().numpy().astype(np.float32)
    jobs = [Job(family, tk, seed=1000 + j, z=z, gamma=gamma, split=split, stop_after_success=0) for j, tk in enumerate(ev_tasks)]
    return np.array([e.success for e in engine.run(jobs, "eval")], float)


def probe(engine, family, pool, n, seed, split="train"):
    rng = np.random.default_rng(seed)
    jobs = [Job(family, pool[int(rng.integers(len(pool)))], seed=int((seed * 7919 + i + 1) % (2 ** 31)), z=None, split=split) for i in range(n)]
    return engine.run(jobs, "probe")


def warm_start(comp, family, pool, mask_mode, seed, split="train"):
    """Returns (mu0 (dz,), weights or None, probe features or None, n probe episodes used)."""
    cfg = comp.cfg
    dz = comp.bank.dz
    if comp.gate is None or not cfg.gate.enabled:
        return torch.zeros(dz), None, None, 0
    eps = probe(comp.engine, family, pool, cfg.gate.n_probe, seed, split)
    feats = GT.probe_features(eps)
    mask = hidden_mask_for(family, comp.bank.names, mask_mode, cfg.gate.mask_same_stem)
    mu0, w = comp.gate.warm_start(feats, comp.bank.vectors(), mask, cfg.gate.mode)
    return mu0.detach().cpu(), w.detach().cpu().numpy(), feats, cfg.gate.n_probe


def adapt_and_evaluate(comp, family, tasks, *, rounds, checkpoints, key_mode, seed, split="train", mask_mode="meta", shuffle=False, collect=False):
    """Full protocol for one family; returns a result dict (see keys below). `tasks` = the family's 50 instances."""
    cfg, ic = comp.cfg, comp.cfg.inner
    ev, pool = meta_world.eval_adapt_split(family, tasks, cfg.env.n_eval_instances)
    base = evaluate_context(comp.engine, family, ev, None, cfg.policy.gamma, split)
    mu0, w, feats, n_probe = warm_start(comp, family, pool, mask_mode, seed, split)
    curve, per_inst = {}, {}

    def on_round(r, mu):
        if r in checkpoints:
            s = evaluate_context(comp.engine, family, ev, mu, cfg.policy.gamma, split)
            curve[r], per_inst[r] = float(s.mean()), s.tolist()

    tol = ic.dense_round_true if key_mode == "true" else ic.dense_round_phi
    res = IN.adapt_context(comp.engine, family, pool, dz=comp.bank.dz, sigma=ic.sigma_mult * comp.bank.rms, lr=ic.lr_mult * comp.bank.rms,
                           G=ic.G, M=ic.M, rounds=rounds, mu0=mu0, seed=seed, key_mode=key_mode, phi=comp.phi, smooth_lam=cfg.phi.smooth_lambda, tol=tol,
                           split=split, shuffle=shuffle, gamma=cfg.policy.gamma, collect=collect, on_round=on_round, device=comp.device)
    out = dict(family=family, split=split, seed=seed, key_mode=key_mode, shuffled=shuffle, n_eval=len(ev), base_succ=float(base.mean()),
               curve=curve, per_instance=per_inst, episodes={r: n_probe + r * ic.M * ic.G for r in curve}, n_probe=n_probe,
               gate_weights_top=None if w is None else [(["<null>"] + list(comp.bank.names))[i] for i in np.argsort(-w)[:3]],
               mu_norm=float(res.mu.norm()), inner_stats=res.stats)
    if collect:
        out["groups"] = res.groups
    return out
