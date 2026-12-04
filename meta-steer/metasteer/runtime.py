"""Device selection, seeding, JSONL logging and episode accounting."""
from __future__ import annotations
import json, os, random, time
from collections import defaultdict
import numpy as np
import torch


def resolve_device(spec="auto"):
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = torch.device(spec)
    if d.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {spec!r} requested but CUDA is not available")
    return d


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup(cfg):
    """Apply runtime settings; returns the torch.device."""
    torch.set_num_threads(max(1, int(cfg.runtime.torch_threads)))
    seed_everything(cfg.runtime.seed)
    return resolve_device(cfg.runtime.device)


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


class JsonlLogger:
    """Append-only JSON-lines log; each record carries wall time."""
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.t0 = time.time()

    def log(self, **kw):
        kw.setdefault("t", round(time.time() - self.t0, 2))
        with open(self.path, "a") as f:
            f.write(json.dumps(kw, default=_jsonable) + "\n")


class Ledger:
    """Counts simulated episodes by category so every reported budget is auditable."""
    def __init__(self):
        self.c = defaultdict(int)

    def add(self, cat, n):
        self.c[cat] += int(n)

    @property
    def total(self):
        return sum(self.c.values())

    def snapshot(self):
        return dict(self.c)


def run_paths(run_dir):
    p = dict(run=run_dir, ckpt=os.path.join(run_dir, "ckpt"), logs=os.path.join(run_dir, "logs"), demos=os.path.join(run_dir, "demos"),
             results=os.path.join(run_dir, "results"))
    for k, v in p.items():
        os.makedirs(v, exist_ok=True)
    return p
