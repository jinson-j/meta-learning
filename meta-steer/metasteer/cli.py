"""Command line interface:  python -m metasteer.cli <command> --config configs/<x>.yaml [--set section.key=value ...] [--run-dir DIR]

Commands: demos | base | proxy | phi | import-legacy | meta | eval-reserve | heldout-declare | heldout-eval | all | status
The 5 real held-out families are only reachable through heldout-declare -> heldout-eval (see data/heldout.py)."""
from __future__ import annotations
import argparse, os, sys, time
import yaml


def _parse_args(argv):
    ap = argparse.ArgumentParser(prog="metasteer")
    ap.add_argument("command", choices=["demos", "base", "proxy", "phi", "import-legacy", "meta", "eval-reserve", "heldout-declare", "heldout-eval", "all", "status"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value", help="override a config value (YAML syntax for the value)")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--legacy-root", default=".", help="import-legacy: repo root holding cache/base.pt and cache/latent.pt")
    ap.add_argument("--controls", action="store_true", help="eval-reserve / heldout-eval: also run the shuffled-advantage control")
    ap.add_argument("--declaration", default=None, help="heldout-eval: id of the declared look, e.g. HL-001")
    ap.add_argument("--purpose", default=None); ap.add_argument("--measure", default=None); ap.add_argument("--rule", default=None)
    return ap.parse_args(argv)


def load_config(path, overrides=(), run_dir=None):
    from metasteer.config import Config
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    for o in overrides:
        key, _, val = o.partition("=")
        sec, _, name = key.partition(".")
        if not name:
            raise ValueError(f"--set expects section.key=value, got {o!r}")
        d.setdefault(sec, {})[name] = yaml.safe_load(val)
    if run_dir:
        d.setdefault("paths", {})["run_dir"] = run_dir
    return Config.from_dict(d)


class Ctx:
    def __init__(self, cfg):
        from metasteer import runtime
        from metasteer.data import splits as SP
        self.cfg = cfg
        self.device = runtime.setup(cfg)
        self.paths = runtime.run_paths(cfg.paths.run_dir)
        self.ledger = runtime.Ledger()
        self.splits = SP.get_splits(cfg)
        cfg.dump(os.path.join(self.paths["run"], "config.yaml"))
        self._logs = {}
        self.runtime = runtime

    def log(self, name):
        if name not in self._logs:
            self._logs[name] = self.runtime.JsonlLogger(os.path.join(self.paths["logs"], f"{name}.jsonl"))
        return self._logs[name]


def _components(ctx, **kw):
    from metasteer.components import load_components
    return load_components(ctx.cfg, ctx.paths, ctx.device, ctx.ledger, **kw)


def cmd_demos(ctx):
    from metasteer.learn import stages
    return stages.collect_demos(ctx.cfg, ctx.splits["B"], ctx.paths, ctx.log("demos"))


def cmd_base(ctx):
    from metasteer.components import ckpt_paths
    from metasteer.learn import stages
    return stages.train_base(ctx.cfg, ctx.splits["B"], ctx.paths, ctx.device, ckpt_paths(ctx.paths), ctx.log("base"))


def cmd_proxy(ctx):
    from metasteer.components import ckpt_paths
    from metasteer.learn import stages
    return stages.train_proxy(ctx.cfg, ctx.splits["B"], ctx.paths, ctx.device, ckpt_paths(ctx.paths), ctx.log("proxy"))


def cmd_phi(ctx):
    from metasteer.components import ckpt_paths
    from metasteer.learn import stages
    return stages.pretrain_phi(ctx.cfg, ctx.splits["B"], ctx.paths, ctx.device, ckpt_paths(ctx.paths), ctx.log("phi"))


def cmd_import_legacy(ctx, legacy_root):
    from metasteer.components import ckpt_paths
    from metasteer.learn import stages
    return stages.import_legacy(legacy_root, ckpt_paths(ctx.paths))


def cmd_meta(ctx):
    from metasteer.envs import meta_world
    from metasteer.learn.meta import MetaTrainer
    comp = _components(ctx)
    try:
        tasks = meta_world.load_tasks("train", ctx.cfg.paths.cache_dir, ctx.cfg.env.task_seed)
        trainer = MetaTrainer(comp, ctx.splits, tasks, ctx.paths, ctx.log("meta"), ctx.ledger)
        trainer.run()
        return dict(iterations=trainer.it_done, ledger=ctx.ledger.snapshot())
    finally:
        comp.vec.close()


def _eval_families(ctx, comp, families, tasks, split, mask_mode, group, controls, tag):
    from metasteer.eval import metrics as MT, protocol as PR
    cfg = ctx.cfg
    rows, log = [], ctx.log(tag)
    for f in families:
        for seed in cfg.eval.seeds:
            for shuffle in ((False, True) if controls else (False,)):
                t0 = time.time()
                res = PR.adapt_and_evaluate(comp, f, tasks[f], rounds=cfg.eval.rounds, checkpoints=set(cfg.eval.checkpoints), key_mode=cfg.eval.key_mode, seed=seed,
                                            split=split, mask_mode=mask_mode, shuffle=shuffle)
                r = MT.rows_from_result(res, group)
                rows += r
                log.log(**{k: v for k, v in res.items() if k not in ("inner_stats", "per_instance")}, secs=round(time.time() - t0, 1))
                print(f"[{tag}] {f:24s} seed {seed} {'shuffled' if shuffle else 'true    '} base {res['base_succ']:.2f} -> " +
                      " ".join(f"n{res['episodes'][k]}:{res['curve'][k]:.2f}" for k in sorted(res['curve'])), flush=True)
    path = os.path.join(ctx.paths["results"], f"{tag}.csv")
    MT.write_csv(path, rows)
    print(MT.format_summary(MT.summarize(rows)))
    return dict(csv=path, n_rows=len(rows), ledger=ctx.ledger.snapshot())


def cmd_eval_reserve(ctx, controls):
    from metasteer.envs import meta_world
    comp = _components(ctx, need_phi=True, need_gate=ctx.cfg.gate.enabled, phi_source=ctx.cfg.eval.phi_source)
    try:
        tasks = meta_world.load_tasks("train", ctx.cfg.paths.cache_dir, ctx.cfg.env.task_seed)
        return _eval_families(ctx, comp, ctx.splits["Q"], tasks, "train", "meta", "reserve", controls, "eval_reserve")
    finally:
        comp.vec.close()


def cmd_heldout_declare(ctx, a):
    from metasteer.data import heldout
    for n, v in (("--purpose", a.purpose), ("--measure", a.measure), ("--rule", a.rule)):
        if not v:
            raise SystemExit(f"heldout-declare requires {n}")
    did = heldout.declare(ctx.cfg.paths.exp_log, ctx.cfg.material_hash(), a.purpose, a.measure, a.rule)
    print(f"declared {did} in {ctx.cfg.paths.exp_log} (config hash {ctx.cfg.material_hash()}). Nothing was run. "
          f"Run it with: heldout-eval --declaration {did}  (same config)")
    return dict(declaration=did)


def cmd_heldout_eval(ctx, a):
    # every setting that matters (eval.phi_source, gate.enabled, budgets, seeds) is part of the declared config hash
    from metasteer.data import heldout
    from metasteer.data.splits import HELDOUT_NAMES
    from metasteer.envs import meta_world
    if not a.declaration:
        raise SystemExit("heldout-eval requires --declaration HL-NNN (declare the look in the experiment log first)")
    token = heldout.authorize(ctx.cfg.paths.exp_log, a.declaration, ctx.cfg.material_hash())     # marks the declaration consumed BEFORE anything is touched
    comp = _components(ctx, need_phi=True, need_gate=ctx.cfg.gate.enabled, phi_source=ctx.cfg.eval.phi_source)
    try:
        comp.engine.authorize_heldout(token)
        tasks = meta_world.load_tasks("test", ctx.cfg.paths.cache_dir, ctx.cfg.env.task_seed, token)
        assert sorted(tasks) == sorted(HELDOUT_NAMES), f"unexpected held-out families {sorted(tasks)}"
        return _eval_families(ctx, comp, list(HELDOUT_NAMES), tasks, "test", "none", "heldout", a.controls, f"heldout_{a.declaration}")
    finally:
        comp.vec.close()


def cmd_status(ctx):
    from metasteer.components import ckpt_paths
    cp = ckpt_paths(ctx.paths)
    for k, v in cp.items():
        print(f"{k:12s} {'present' if os.path.exists(v) else 'missing':8s} {v}")
    print({k: len(v) for k, v in ctx.splits.items()}, "config hash", ctx.cfg.material_hash())


def main(argv=None):
    a = _parse_args(sys.argv[1:] if argv is None else argv)
    cfg = load_config(a.config, a.set, a.run_dir)
    ctx = Ctx(cfg)
    if a.command == "demos": out = cmd_demos(ctx)
    elif a.command == "base": out = cmd_base(ctx)
    elif a.command == "proxy": out = cmd_proxy(ctx)
    elif a.command == "phi": out = cmd_phi(ctx)
    elif a.command == "import-legacy": out = cmd_import_legacy(ctx, a.legacy_root)
    elif a.command == "meta": out = cmd_meta(ctx)
    elif a.command == "eval-reserve": out = cmd_eval_reserve(ctx, a.controls)
    elif a.command == "heldout-declare": out = cmd_heldout_declare(ctx, a)
    elif a.command == "heldout-eval": out = cmd_heldout_eval(ctx, a)
    elif a.command == "status": out = cmd_status(ctx)
    elif a.command == "all":                      # never touches the held-out families
        out = {}
        for name, fn in (("demos", cmd_demos), ("base", cmd_base), ("proxy", cmd_proxy), ("phi", cmd_phi), ("meta", cmd_meta)):
            t0 = time.time(); out[name] = fn(ctx); print(f"[all] {name} done in {time.time()-t0:.0f}s", flush=True)
        out["eval_reserve"] = cmd_eval_reserve(ctx, a.controls)
    print(out)
    return out


if __name__ == "__main__":
    main()
