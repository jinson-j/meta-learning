"""Typed configuration. Every knob lives here; unknown keys raise (a typo in a YAML file must never be silently ignored).

Config sections are flat dataclasses; `Config.from_dict` / `Config.load` build them from nested dicts / YAML.
`material_hash` identifies the experiment-defining settings (it ignores paths, device and parallelism) and is what the held-out declaration binds to."""
from __future__ import annotations
import dataclasses, hashlib, json, os
from dataclasses import dataclass, field, asdict
from typing import List
import yaml


@dataclass
class PathsCfg:
    run_dir: str = "runs/default"          # everything this run writes (ckpt/, logs/, demos/ unless demos.dir is set)
    cache_dir: str = "cache"               # task-instance cache (shared across runs)
    exp_log: str = "exp_log.md"            # append-only experiment log (held-out declarations live here)


@dataclass
class RuntimeCfg:
    device: str = "auto"                   # auto | cpu | cuda | cuda:N
    seed: int = 0
    torch_threads: int = 1


@dataclass
class EnvCfg:
    horizon: int = 200
    n_workers: int = 2                     # simulator worker processes; 0 = simulate inline in the main process
    n_slots: int = 8                       # episodes simulated concurrently (policy inference is batched across them)
    mp_start: str = "spawn"                # multiprocessing start method for workers
    n_eval_instances: int = 20             # per family, fixed; the remaining 30 instances are the adaptation pool
    task_seed: int = 0                     # seed of metaworld.ML45(seed=...) that defines the 50 task instances per family


@dataclass
class SplitCfg:
    split_seed: int = 0
    n_reserve: int = 9                     # Q: reserve families, never used in any training / meta-training
    n_unseen: int = 9                      # U: meta-pool families the base never sees demos of
    # explicit override for small runs, e.g. {"B": [...], "U": [...], "Q": [...]}; empty = derive from the stem-grouped split
    override_B: List[str] = field(default_factory=list)
    override_U: List[str] = field(default_factory=list)
    override_Q: List[str] = field(default_factory=list)


@dataclass
class PolicyCfg:
    chunk_h: int = 8
    exec_len: int = 4
    euler_steps: int = 10
    base_hidden: int = 512
    base_depth: int = 3
    proxy_hidden: int = 256
    proxy_depth: int = 3
    ctx_dim: int = 16
    gamma: float = 1.0                     # steering strength in v = v_base + gamma * (f(z) - f(0))


@dataclass
class DemoCfg:
    dir: str = ""                          # "" -> <run_dir>/demos. May point at a directory of legacy demos_<family>.npz files.
    n_per_family: int = 100                # successful noisy-expert episodes kept per base family
    attempt_cap: int = 220
    noise: float = 0.1                     # executed action = expert + noise; label = clean expert action (DART-style)
    tail: int = 10                         # steps kept after the first success
    val_eps_per_family: int = 5            # last episodes of each family held out for base-policy validation loss


@dataclass
class BaseTrainCfg:
    steps: int = 16000
    batch: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    ckpt_every: int = 1000


@dataclass
class ProxyTrainCfg:
    steps: int = 12000
    batch: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    p_null: float = 0.2                    # context dropout to the null context z = 0 (classifier-free-guidance style)
    log_every: int = 2000


@dataclass
class PhiCfg:
    hidden: int = 128
    depth: int = 2
    smooth_lambda: float = 0.05            # FIXED (not learned) smoothness term: -lambda * mean_t ||a_t - a_{t-1}||^2
    rank_tau: float = 1.0                  # temperature of the pairwise logistic ranking loss
    rank_margin: float = 0.5               # true dense-return gap (env reward units) needed to count a pair as ordered
    lr: float = 1e-3
    weight_decay: float = 1e-4
    pretrain_steps: int = 2000             # stage "phi": progress-ranking pretraining on expert demos (training-time only); 0 = skip
    pretrain_batch: int = 1024
    pretrain_min_gap: int = 5              # minimum step gap of a (earlier, later) demo pair
    buffer_groups: int = 4096


@dataclass
class GateCfg:
    enabled: bool = True
    hidden: int = 128
    n_probe: int = 2                       # unsteered probe episodes whose summary features feed the gate (counted in the budget)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    target_temp: float = 0.1               # softmax temperature of the measured-score target distribution
    dense_weight: float = 0.5              # score = success_rate + dense_weight * mean_dense / (10 * horizon)
    n_cand: int = 8                        # candidate contexts (null + random bank members) measured per gate training sample
    n_gate_eval: int = 3                   # episodes per candidate
    mask_same_stem: bool = True            # when training on family f, hide f's own context and every same-stem family's (simulates "uncovered")
    mode: str = "mixture"                  # mixture | argmax  (how softmax weights become the warm-start mean)
    buffer_size: int = 2048


@dataclass
class InnerCfg:
    G: int = 8                             # contexts per group (antithetic pairs; must be even)
    M: int = 2                             # groups (task instances) per round
    rounds: int = 32
    sigma_mult: float = 0.5                # sigma = sigma_mult * context rms
    lr_mult: float = 0.1                   # Adam lr on mu = lr_mult * context rms
    dense_round_true: float = 0.01         # tie tolerance of the lexicographic key when the return is the env dense reward
    dense_round_phi: float = 0.01          # ... when the return is the learned-potential return (units of Phi)


@dataclass
class MetaCfg:
    iterations: int = 20
    n_inner: int = 18                      # families per meta-iteration subset S (true reward available inside S)
    fams_per_iter: int = 4                 # families of S actually processed per iteration (compute control)
    phi_warmup_iters: int = 1              # iterations whose inner loops rank by TRUE return (before Phi is trusted)
    n_post_groups: int = 1                 # post-update probe groups (G contexts around the adapted mu) per processed family
    phi_steps: int = 50
    phi_batch_groups: int = 32
    gate_steps: int = 50
    gate_batch: int = 32
    eval_every: int = 5                    # test phase on pool-remainder + reserve every N iterations (0 = never)
    n_test_rest: int = 4                   # remainder families evaluated per test phase
    n_test_reserve: int = 4                # reserve families evaluated per test phase
    eval_rounds: int = 8                   # inner-loop rounds in the test phase
    eval_checkpoints: List[int] = field(default_factory=lambda: [0, 2, 4, 8])
    ckpt_every: int = 1
    proxy_update: bool = False             # optional CAVIA-style outer update of the proxy weights (UNVALIDATED; off by default)
    proxy_steps: int = 20
    proxy_lr: float = 1e-4
    proxy_top_frac: float = 0.25           # top fraction of each group (true key) used as targets for the proxy update
    proxy_anchor: float = 1.0              # weight of the null-context anchor f(.;0) == f_old(.;0)


@dataclass
class EvalCfg:
    rounds: int = 32
    checkpoints: List[int] = field(default_factory=lambda: [0, 4, 8, 16, 32])
    key_mode: str = "phi"                  # what ranks episodes at test time: "phi" (success + learned potential) | "success_only"
    phi_source: str = "meta"               # "meta" (meta-trained Phi) | "pretrained" (demo-progress-pretrained Phi only; ablation)
    seeds: List[int] = field(default_factory=lambda: [0])


SECTIONS = dict(paths=PathsCfg, runtime=RuntimeCfg, env=EnvCfg, splits=SplitCfg, policy=PolicyCfg, demos=DemoCfg, base=BaseTrainCfg,
                proxy=ProxyTrainCfg, phi=PhiCfg, gate=GateCfg, inner=InnerCfg, meta=MetaCfg, eval=EvalCfg)
# fields that do not change what the experiment *is* (hardware / filesystem): excluded from the material hash
_NON_MATERIAL = {"paths": None, "runtime": {"device", "torch_threads"}, "env": {"n_workers", "n_slots", "mp_start"}}


def _coerce(default, v):
    """YAML quirks: '1e-3' parses as a string; ints written for float fields stay ints."""
    if isinstance(default, bool):
        if not isinstance(v, bool):
            raise ValueError(f"expected bool, got {v!r}")
        return v
    if isinstance(default, float):
        return float(v)
    if isinstance(default, int):
        if isinstance(v, float) and v == int(v):
            return int(v)
        if isinstance(v, str):
            return int(v)
        if not isinstance(v, int):
            raise ValueError(f"expected int, got {v!r}")
        return v
    if isinstance(default, list):
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"expected list, got {v!r}")
        return list(v)
    return v


def _build(cls, d):
    d = {} if d is None else dict(d)
    inst = cls()
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown config keys in section {cls.__name__}: {sorted(unknown)}")
    for k, v in d.items():
        setattr(inst, k, _coerce(getattr(inst, k), v))
    return inst


@dataclass
class Config:
    paths: PathsCfg = field(default_factory=PathsCfg)
    runtime: RuntimeCfg = field(default_factory=RuntimeCfg)
    env: EnvCfg = field(default_factory=EnvCfg)
    splits: SplitCfg = field(default_factory=SplitCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    demos: DemoCfg = field(default_factory=DemoCfg)
    base: BaseTrainCfg = field(default_factory=BaseTrainCfg)
    proxy: ProxyTrainCfg = field(default_factory=ProxyTrainCfg)
    phi: PhiCfg = field(default_factory=PhiCfg)
    gate: GateCfg = field(default_factory=GateCfg)
    inner: InnerCfg = field(default_factory=InnerCfg)
    meta: MetaCfg = field(default_factory=MetaCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    @staticmethod
    def from_dict(d):
        d = {} if d is None else dict(d)
        unknown = set(d) - set(SECTIONS)
        if unknown:
            raise ValueError(f"unknown config sections: {sorted(unknown)}")
        cfg = Config()
        for name, cls in SECTIONS.items():
            setattr(cfg, name, _build(cls, d.get(name)))
        cfg.validate()
        return cfg

    @staticmethod
    def load(path):
        with open(path) as f:
            return Config.from_dict(yaml.safe_load(f))

    def to_dict(self):
        return asdict(self)

    def dump(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    def material_hash(self):
        d = self.to_dict()
        for sec, drop in _NON_MATERIAL.items():
            if drop is None:
                d.pop(sec)
            else:
                for k in drop:
                    d[sec].pop(k)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def validate(self):
        assert self.inner.G % 2 == 0 and self.inner.G >= 2, "inner.G must be a positive even number (antithetic pairs)"
        assert self.inner.M >= 1 and self.inner.rounds >= 0
        assert self.policy.exec_len <= self.policy.chunk_h, "exec_len cannot exceed chunk_h"
        assert self.env.horizon > 0 and self.env.n_slots >= 1 and self.env.n_workers >= 0
        assert 0 < self.env.n_eval_instances < 50, "need at least one adaptation instance (50 instances per family)"
        assert self.gate.mode in ("mixture", "argmax")
        assert self.eval.key_mode in ("phi", "success_only")
        assert self.eval.phi_source in ("meta", "pretrained")
        assert self.gate.n_cand >= 2
        assert not self.gate.enabled or (self.gate.n_probe >= 1 and self.gate.n_gate_eval >= 1), "gate needs n_probe >= 1 and n_gate_eval >= 1"
        assert self.meta.n_post_groups >= 0 and self.meta.iterations >= 0 and self.meta.fams_per_iter >= 1
        assert self.phi.pretrain_min_gap >= 1 and self.inner.sigma_mult > 0 and self.inner.lr_mult > 0
        assert self.meta.n_inner >= 1 and self.meta.fams_per_iter >= 1
        assert all(c <= self.meta.eval_rounds for c in self.meta.eval_checkpoints), "meta.eval_checkpoints must be <= meta.eval_rounds"
        assert all(c <= self.eval.rounds for c in self.eval.checkpoints), "eval.checkpoints must be <= eval.rounds"
        assert 0.0 <= self.proxy.p_null < 1.0
        return self
