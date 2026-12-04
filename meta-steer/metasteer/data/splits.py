"""Family splits of Meta-World ML45.

ML45 has 45 TRAIN families and 5 TEST ("held-out") families. The 5 held-out families are never part of any split here: they are reachable only
through the declaration guard in data/heldout.py.

Within the 45 train families we derive three stem-grouped buckets (families with the same name stem, e.g. button-press / button-press-wall, always
land in the same bucket so near-duplicates never straddle a boundary):
    B  base families      expert demos exist; the base policy, the context bank and the Phi pretraining see only these
    U  unseen families    meta-pool members the base policy never saw demos of
    Q  reserve            never used by any component, kept for clean evaluation
The meta-pool that rotating meta-iterations draw their subsets from is B + U."""
from __future__ import annotations
import numpy as np

HELDOUT_NAMES = ("bin-picking-v3", "box-close-v3", "door-lock-v3", "door-unlock-v3", "hand-insert-v3")


def train_names():
    from metaworld.env_dict import ML45_V3
    return sorted(ML45_V3["train"].keys())


def stem(name):
    t = name.replace("-v3", "").split("-")[0]
    return "assem" if t in ("assembly", "disassemble") else t


def make_splits(seed=0, n_reserve=9, n_unseen=9, names=None):
    """Identical algorithm to the research testbed (so splits agree with the recorded results): permute stems, fill Q, then U, then B."""
    names = train_names() if names is None else sorted(names)
    stems = sorted({stem(n) for n in names})
    perm = list(np.random.default_rng(seed).permutation(stems))
    buckets = {"Q": [], "U": [], "B": []}
    cur = "Q"
    for s in perm:
        fams = [n for n in names if stem(n) == s]
        if cur == "Q" and len(buckets["Q"]) >= n_reserve:
            cur = "U"
        if cur == "U" and len(buckets["U"]) >= n_unseen:
            cur = "B"
        buckets[cur] += fams
    return {k: sorted(v) for k, v in buckets.items()}


def get_splits(cfg):
    """Splits from a Config. Explicit overrides (small runs) must be pairwise disjoint, non-empty for B, and contain no held-out family."""
    s = cfg.splits
    if s.override_B or s.override_U or s.override_Q:
        sp = {"B": sorted(s.override_B), "U": sorted(s.override_U), "Q": sorted(s.override_Q)}
        allf = sp["B"] + sp["U"] + sp["Q"]
        assert len(allf) == len(set(allf)), "split overrides overlap"
        assert sp["B"], "override_B must be non-empty (the base policy needs demo families)"
        bad = [f for f in allf if f in HELDOUT_NAMES]
        assert not bad, f"held-out families cannot appear in splits: {bad}"
        known = set(train_names())
        unknown = [f for f in allf if f not in known]
        assert not unknown, f"not ML45 train families: {unknown}"
        return sp
    return make_splits(s.split_seed, s.n_reserve, s.n_unseen)


def meta_pool(splits):
    """B + U, sorted."""
    return sorted(splits["B"] + splits["U"])
