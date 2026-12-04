"""Result tables: long-format rows from protocol results, CSV writing and plain-python summaries (no pandas needed)."""
from __future__ import annotations
import csv, os
from collections import defaultdict
import numpy as np

ROW_KEYS = ["family", "split", "group", "seed", "control", "key_mode", "base_succ", "round", "episodes", "succ", "n_eval", "n_probe", "mu_norm"]


def rows_from_result(res, group="", control=None):
    ctl = control if control is not None else ("shuffled" if res.get("shuffled") else "true")
    return [dict(family=res["family"], split=res["split"], group=group, seed=res["seed"], control=ctl, key_mode=res["key_mode"], base_succ=res["base_succ"],
                 round=r, episodes=res["episodes"][r], succ=res["curve"][r], n_eval=res["n_eval"], n_probe=res["n_probe"], mu_norm=res["mu_norm"])
            for r in sorted(res["curve"])]


def write_csv(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ROW_KEYS)
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    """Mean success per (split, control, episodes) across families and seeds, plus the unsteered base mean, as a list of dicts."""
    by, base = defaultdict(list), defaultdict(dict)
    for r in rows:
        by[(r["split"], r["control"], r["episodes"])].append(r["succ"])
        base[(r["split"], r["control"])][(r["family"], r["seed"])] = r["base_succ"]
    out = []
    for (split, ctl, eps), v in sorted(by.items()):
        b = base[(split, ctl)]
        out.append(dict(split=split, control=ctl, episodes=eps, mean_succ=float(np.mean(v)), n_rows=len(v), mean_base=float(np.mean(list(b.values())))))
    return out


def format_summary(summary):
    lines = [f"{'split':8s} {'control':9s} {'episodes':>8s} {'success':>8s} {'base':>6s} {'n':>4s}"]
    for s in summary:
        lines.append(f"{s['split']:8s} {s['control']:9s} {s['episodes']:8d} {s['mean_succ']:8.3f} {s['mean_base']:6.3f} {s['n_rows']:4d}")
    return "\n".join(lines)
