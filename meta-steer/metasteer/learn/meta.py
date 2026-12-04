"""Rotating-subset meta-training of the learned components (reward proposer Phi, gate over the context bank; optionally the proxy weights).

One meta-iteration k:
  1. Draw a random subset S_k of the meta-pool (B + U families). Inside S_k the TRUE reward (env dense reward + success) is available for learning;
     the remainder pool \\ S_k and the reserve Q are what we TEST on (test phase: no true reward in the loop, only success + learned Phi).
  2. For `fams_per_iter` families of S_k: [gate warm start] -> context-space inner loop (learn/inner.py; ranks by TRUE return during the first
     `phi_warmup_iters` iterations, by the current Phi afterwards) -> POST-UPDATE probe group(s): G contexts around the adapted mean, with true returns.
  3. Phi outer update: pairwise ranking loss so that the potential return Phi(s_T) - Phi(s_0) - lambda*smoothness orders same-instance episodes the way their
     TRUE return does (episodes from every inner round, plus the post-update probes).   [our reading of "rank episodes against post-update return"]
  4. Gate outer update: for each processed family, candidate contexts (null + random bank members; the family's own / same-stem contexts HIDDEN) are measured on
     the true score; the gate is trained with a listwise KL to softmax(score/T) given the probe features.
  5. Optional (default OFF, UNVALIDATED): CAVIA-style outer update of the proxy weights by reward-weighted flow matching on the best episodes of each
     group, anchored so the null-context branch f(.;0) does not drift.
  6. Every `eval_every` iterations: test phase on remainder + reserve families with budget curves.
Honest caveat built into the logs: a family in the remainder at iteration k may have been in S_j for j < k, so 'remainder' results track fit; only the
RESERVE (never used) and the guarded real held-out families are clean generalisation measurements."""
from __future__ import annotations
import copy, os, time
import numpy as np
import torch
from metasteer.data.splits import meta_pool
from metasteer.envs import meta_world
from metasteer.envs.rollout import Job
from metasteer.eval import protocol as PR
from metasteer.learn import inner as IN
from metasteer.models import gate as GT, proposer as PH, proxy as PX
from metasteer.components import ckpt_paths


def ensure_phi_gate(comp, paths, log=None):
    """Meta-training start state. Fresh run: Phi from the demo-progress pretraining (phi_pretrained.pt) if present, else random (logged); gate fresh.
    Resumed run (meta_state.pt present): Phi and gate from their latest meta checkpoints."""
    cfg, cp = comp.cfg, ckpt_paths(paths)
    resumed = os.path.exists(cp["meta"])
    if resumed and os.path.exists(cp["phi"]):                       # resume: the latest meta-trained Phi / gate overwrite whatever the components were built with
        loaded = PH.load_phi(cp["phi"], comp.device)
        if comp.phi is None:
            comp.phi = loaded
        else:
            comp.phi.load_state_dict(loaded.state_dict())
    elif comp.phi is None:
        if os.path.exists(cp["phi_pre"]):
            comp.phi = PH.load_phi(cp["phi_pre"], comp.device)
        else:
            comp.phi = PH.PhiNet(cfg.phi.hidden, cfg.phi.depth).to(comp.device).eval()
            if log:
                log.log(stage="meta_init", note="Phi initialised from scratch (no pretrained checkpoint found)")
    if cfg.gate.enabled:
        if resumed and os.path.exists(cp["gate"]):
            loaded = GT.load_gate(cp["gate"], comp.device)
            if comp.gate is None:
                comp.gate = loaded
            else:
                comp.gate.load_state_dict(loaded.state_dict())
        elif comp.gate is None:
            comp.gate = GT.Gate(len(comp.bank.names), cfg.gate.hidden).to(comp.device).eval()
    if cfg.gate.enabled and comp.gate.n_out != len(comp.bank.names) + 1:
        raise ValueError("gate output size does not match the context bank (gate checkpoint from a different bank?)")
    return comp


class MetaTrainer:
    def __init__(self, comp, splits, tasks, paths, log, ledger):
        self.comp, self.cfg, self.splits, self.tasks, self.paths, self.log, self.ledger = comp, comp.cfg, splits, tasks, paths, log, ledger
        cfg = self.cfg
        self.pool, self.reserve = meta_pool(splits), list(splits["Q"])
        if len(self.pool) < 1:
            raise ValueError("empty meta-pool")
        ensure_phi_gate(comp, paths, log)
        self.cp = ckpt_paths(paths)
        self.dev = comp.device
        self.phi_opt = torch.optim.AdamW(comp.phi.parameters(), cfg.phi.lr, weight_decay=cfg.phi.weight_decay)
        self.phi_buf = PH.GroupBuffer(cfg.phi.buffer_groups, cfg.inner.G)
        self.gate_opt = self.gate_buf = None
        if cfg.gate.enabled:
            self.gate_opt = torch.optim.AdamW(comp.gate.parameters(), cfg.gate.lr, weight_decay=cfg.gate.weight_decay)
            self.gate_buf = GT.GateBuffer(cfg.gate.buffer_size, comp.gate.n_out, cfg.gate.n_cand)
        self.proxy_opt = self.proxy_anchor = None
        if cfg.meta.proxy_update:
            self.proxy_anchor = copy.deepcopy(comp.proxy).eval()
            for p in self.proxy_anchor.parameters():
                p.requires_grad_(False)
            for p in comp.proxy.parameters():
                p.requires_grad_(True)
            self.proxy_opt = torch.optim.AdamW(comp.proxy.parameters(), cfg.meta.proxy_lr, weight_decay=0.0)
        self.np_rng = np.random.default_rng(cfg.runtime.seed + 99)
        self.it_done, self.gate_trained = 0, False
        if os.path.exists(self.cp["meta"]):
            self._load_state()

    # ---------------------------------------------------------------- persistence
    def _save_state(self):
        c = self.comp
        PH.save_phi(self.cp["phi"], c.phi, self.cfg.phi.hidden, self.cfg.phi.depth, extra=dict(meta_iters=self.it_done, ledger=self.ledger.snapshot()))
        if self.cfg.gate.enabled:
            GT.save_gate(self.cp["gate"], c.gate, self.cfg.gate.hidden, extra=dict(meta_iters=self.it_done, trained=self.gate_trained))
        if self.cfg.meta.proxy_update:
            PX.save_proxy(self.cp["proxy_meta"], c.proxy, c.bank, self.cfg.policy.proxy_hidden, self.cfg.policy.proxy_depth, extra=dict(meta_iters=self.it_done))
        st = dict(it_done=self.it_done, gate_trained=self.gate_trained, phi_opt=self.phi_opt.state_dict(), phi_buf=self.phi_buf.state(),
                  ledger=self.ledger.snapshot())
        if self.cfg.gate.enabled:
            st.update(gate_opt=self.gate_opt.state_dict(), gate_buf=self.gate_buf.state())
        if self.proxy_opt is not None:
            st.update(proxy_opt=self.proxy_opt.state_dict())
        torch.save(st, self.cp["meta"])

    def _load_state(self):
        st = torch.load(self.cp["meta"], map_location="cpu", weights_only=False)
        self.it_done, self.gate_trained = int(st["it_done"]), bool(st["gate_trained"])
        self.phi_opt.load_state_dict(st["phi_opt"]); self.phi_buf.load(st["phi_buf"])
        if self.cfg.gate.enabled and "gate_opt" in st:
            self.gate_opt.load_state_dict(st["gate_opt"]); self.gate_buf.load(st["gate_buf"])
        if self.proxy_opt is not None and "proxy_opt" in st:
            self.proxy_opt.load_state_dict(st["proxy_opt"])
        for k, v in st["ledger"].items():
            self.ledger.c[k] = int(v)
        if self.log:
            self.log.log(stage="meta_resume", it_done=self.it_done)

    # ---------------------------------------------------------------- one family inside S_k
    def _process_family(self, it, f, key_mode, rng):
        comp, cfg, ic, mc = self.comp, self.cfg, self.cfg.inner, self.cfg.meta
        eng, dz = comp.engine, comp.bank.dz
        _ev, pool = meta_world.eval_adapt_split(f, self.tasks[f], cfg.env.n_eval_instances)      # evaluation instances are never touched in training
        seed = int(rng.integers(1 << 30))
        sigma, lr = ic.sigma_mult * comp.bank.rms, ic.lr_mult * comp.bank.rms
        use_gate = cfg.gate.enabled and comp.gate is not None
        mask = PR.hidden_mask_for(f, comp.bank.names, "meta", cfg.gate.mask_same_stem)
        feats, mu0 = None, torch.zeros(dz)
        if use_gate:
            feats = GT.probe_features(PR.probe(eng, f, pool, cfg.gate.n_probe, seed))
            if self.gate_trained:
                mu0 = comp.gate.warm_start(feats, comp.bank.vectors(), mask, cfg.gate.mode)[0].detach().cpu()
        tol = ic.dense_round_true if key_mode == "true" else ic.dense_round_phi
        pre_acc = None
        res = IN.adapt_context(eng, f, pool, dz=dz, sigma=sigma, lr=lr, G=ic.G, M=ic.M, rounds=ic.rounds, mu0=mu0, seed=seed, key_mode=key_mode, phi=comp.phi,
                               smooth_lam=cfg.phi.smooth_lambda, tol=tol, gamma=cfg.policy.gamma, collect=True, record_chunks=mc.proxy_update, cat="adapt", device=self.dev)
        groups = [g for (_r, _m, g) in res.groups]
        pre_acc = PH.rank_acc_on_groups(comp.phi, groups, cfg.phi.smooth_lambda, cfg.phi.rank_margin, self.dev)     # BEFORE this data trains Phi
        for g in groups:
            self.phi_buf.add(g)
        post = []
        for _ in range(mc.n_post_groups):                                    # post-update probe group: contexts around the adapted mean, fresh instance
            task = pool[int(rng.integers(len(pool)))]
            e = torch.randn(ic.G, dz, generator=torch.Generator().manual_seed(int(rng.integers(1 << 30))))
            jobs = [Job(f, task, seed=int(rng.integers(1 << 31)), z=(res.mu + sigma * e[i]).numpy().astype(np.float32), gamma=cfg.policy.gamma,
                        record_chunks=mc.proxy_update) for i in range(ic.G)]
            grp = eng.run(jobs, "post")
            self.phi_buf.add(grp); post.append(grp)
        if use_gate and feats is not None:
            self._gate_sample(f, pool, feats, mask, rng)
        first = [e for (r, _m, g) in res.groups if r == 1 for e in g]
        post_flat = [e for g in post for e in g]
        info = dict(family=f, key_mode=key_mode, n_adapt_eps=res.n_episodes, mu_norm=float(res.mu.norm()), warm_start_norm=float(mu0.norm()), phi_acc_pre=pre_acc,
                    round1_succ=float(np.mean([e.success for e in first])) if first else None, round1_dense=float(np.mean([e.dense for e in first])) if first else None,
                    post_succ=float(np.mean([e.success for e in post_flat])) if post_flat else None, post_dense=float(np.mean([e.dense for e in post_flat])) if post_flat else None,
                    tie_frac=float(np.mean([s["tie_frac"] for s in res.stats])) if res.stats else None)
        return info, groups + post

    def _gate_sample(self, f, pool, feats, mask, rng):
        comp, cfg = self.comp, self.cfg
        K = len(comp.bank.names)
        allowed = [k for k in range(1, K + 1) if not mask[k]]
        n_pick = min(cfg.gate.n_cand - 1, len(allowed))
        cands = [0] + ([int(k) for k in rng.choice(allowed, size=n_pick, replace=False)] if n_pick > 0 else [])
        if len(cands) < 2:
            return
        vec = comp.bank.vectors().detach().cpu().numpy()
        jobs = []
        for c in cands:
            for _ in range(cfg.gate.n_gate_eval):
                jobs.append(Job(f, pool[int(rng.integers(len(pool)))], seed=int(rng.integers(1 << 31)), z=None if c == 0 else vec[c].astype(np.float32), gamma=cfg.policy.gamma))
        eps = comp.engine.run(jobs, "gate_eval")
        n, scale = cfg.gate.n_gate_eval, 10.0 * cfg.env.horizon
        scores = [float(np.mean([e.success for e in eps[i * n:(i + 1) * n]]) + cfg.gate.dense_weight * np.mean([e.dense for e in eps[i * n:(i + 1) * n]]) / scale)
                  for i in range(len(cands))]
        self.gate_buf.add(feats, cands, scores)

    # ---------------------------------------------------------------- optional proxy-weight outer update (UNVALIDATED)
    def _proxy_update(self, groups):
        mc = self.cfg.meta
        obs_l, ch_l, z_l = [], [], []
        for g in groups:
            if not g or g[0].chunks is None:
                continue
            order = sorted(range(len(g)), key=lambda i: (g[i].success, g[i].dense), reverse=True)
            for i in order[: max(1, int(np.ceil(mc.proxy_top_frac * len(g))))]:
                for (o, ch, z) in g[i].chunks:
                    if z is not None:
                        obs_l.append(o); ch_l.append(ch); z_l.append(torch.from_numpy(z))
        if not obs_l:
            return None
        O, C, Z = (torch.stack(x).to(self.dev) for x in (obs_l, ch_l, z_l))
        proxy, anchor, L = self.comp.proxy, self.proxy_anchor, []
        proxy.train()
        for _ in range(mc.proxy_steps):
            idx = torch.randint(len(O), (min(256, len(O)),), device=self.dev)
            o, x1, z = O[idx], C[idx], Z[idx]
            x0 = torch.randn_like(x1); t = torch.rand(len(x1), device=self.dev); xt = (1 - t[:, None]) * x0 + t[:, None] * x1
            fm = ((proxy(o, xt, t, z) - (x1 - x0)) ** 2).mean()
            z0 = torch.zeros_like(z)
            with torch.no_grad():
                ref0 = anchor(o, xt, t, z0)
            anc = ((proxy(o, xt, t, z0) - ref0) ** 2).mean()
            loss = fm + mc.proxy_anchor * anc
            self.proxy_opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(proxy.parameters(), 1.0); self.proxy_opt.step()
            L.append((float(fm.detach()), float(anc.detach())))
        proxy.eval()
        return dict(n_chunks=len(O), fm=float(np.mean([a for a, _ in L])), anchor=float(np.mean([b for _, b in L])))

    # ---------------------------------------------------------------- test phase
    def test_phase(self, it, rest, rng):
        comp, cfg, mc = self.comp, self.cfg, self.cfg.meta
        recs = []
        for grp_name, pool_f, n in (("remainder", rest, mc.n_test_rest), ("reserve", self.reserve, mc.n_test_reserve)):
            if not pool_f or n <= 0:
                continue
            for f in [str(x) for x in rng.choice(pool_f, size=min(n, len(pool_f)), replace=False)]:
                r = PR.adapt_and_evaluate(comp, f, self.tasks[f], rounds=mc.eval_rounds, checkpoints=set(mc.eval_checkpoints), key_mode=cfg.eval.key_mode,
                                          seed=int(rng.integers(1 << 30)), mask_mode="meta", collect=True)
                groups = [g for (_r, _m, g) in r.pop("groups")]
                r["phi_acc_true"] = PH.rank_acc_on_groups(comp.phi, groups, cfg.phi.smooth_lambda, cfg.phi.rank_margin, self.dev)    # diagnostic only (uses true reward)
                r.pop("inner_stats"); r.pop("per_instance")
                r["group"] = grp_name
                recs.append(r)
                if self.log:
                    self.log.log(stage="test", it=it, **r)
        return recs

    # ---------------------------------------------------------------- main loop
    def iterate(self, it):
        cfg, mc, t0 = self.cfg, self.cfg.meta, time.time()
        rng = np.random.default_rng([cfg.runtime.seed, 10_000, it])
        S = sorted(str(f) for f in rng.choice(self.pool, size=min(mc.n_inner, len(self.pool)), replace=False))
        Sset = set(S)
        rest = [f for f in self.pool if f not in Sset]
        proc = [str(f) for f in rng.choice(S, size=min(mc.fams_per_iter, len(S)), replace=False)]
        key_mode = "true" if it < mc.phi_warmup_iters else "phi"
        infos, all_groups = [], []
        for f in proc:
            info, groups = self._process_family(it, f, key_mode, rng)
            infos.append(info); all_groups += groups
        phi_info = PH.phi_update(self.comp.phi, self.phi_opt, self.phi_buf, self.np_rng, self.dev, mc.phi_steps, mc.phi_batch_groups, cfg.phi.smooth_lambda,
                                 cfg.phi.rank_tau, cfg.phi.rank_margin)
        gate_info = None
        if cfg.gate.enabled:
            gate_info = GT.gate_update(self.comp.gate, self.gate_opt, self.gate_buf, self.np_rng, self.dev, mc.gate_steps, mc.gate_batch, cfg.gate.target_temp)
            self.gate_trained = self.gate_trained or gate_info is not None
        proxy_info = self._proxy_update(all_groups) if (mc.proxy_update and all_groups) else None
        rec = dict(stage="meta", it=it, S=S, processed=proc, n_rest=len(rest), key_mode=key_mode, families=infos, phi_update=phi_info, gate_update=gate_info,
                   proxy_update=proxy_info, ledger=self.ledger.snapshot(), secs=round(time.time() - t0, 1))
        self.log.log(**rec)
        tests = []
        if mc.eval_every and (it + 1) % mc.eval_every == 0:
            tests = self.test_phase(it, rest, rng)
        self.it_done = it + 1
        if mc.ckpt_every and self.it_done % mc.ckpt_every == 0:
            self._save_state()
        return rec, tests

    def run(self):
        out = []
        for it in range(self.it_done, self.cfg.meta.iterations):
            out.append(self.iterate(it))
        self._save_state()
        return out
