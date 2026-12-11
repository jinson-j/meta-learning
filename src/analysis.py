"""Tables from results/: confidence intervals, paired tests against the unsteered policy, retrieval neighbours, failure stages, and the controlled comparisons.
usage: python src/analysis.py   (writes docs/analysis.md)"""

import os, json, glob
import numpy as np
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f"{ROOT}/results"
AB = f"{R}/ablations"
HELD = [
    "bin-picking-v3",
    "box-close-v3",
    "door-lock-v3",
    "door-unlock-v3",
    "hand-insert-v3",
]
KT = [
    "kt-mug-drawer",
    "kt-mug-plate",
    "kt-mug-shelf",
    "kt-open-and-stow",
    "kt-plate-shelf",
]
FAMS = json.load(open(f"{ROOT}/data/splits.json"))["fold0"]["support30"] + [
    "(null vector)"
]
rng = np.random.default_rng(0)


def load(mode, t):
    return json.load(open(f"{R}/{mode}/{t}.json"))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def boot_mean(per_task, B=10000):
    arr = [np.asarray(x, float) for x in per_task]
    m = np.array(
        [np.mean([rng.choice(a, len(a)).mean() for a in arr]) for _ in range(B)]
    )
    return np.percentile(m, [2.5, 97.5])


def null_per(t):
    p = f"{AB}/NULL_{t}.json"
    return json.load(open(p))["per"] if os.path.exists(p) else None


out = []


def table(title, rows, header):
    out.append(f"\n### {title}\n")
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "---|" * len(header))
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")


for name, mode, tasks in (
    ("Meta-World held-out tasks", "test", HELD),
    ("Kitchen tasks", "ood", KT),
):
    rows = []
    fin, nul = [], []
    for t in tasks:
        r = load(mode, t)
        f = r["BASE"]["per_final"]
        n = null_per(t)
        k = int(round(sum(f)))
        lo, hi = wilson(k, len(f))
        fin.append(f)
        if n is not None:
            nul.append(n)
            b = sum(1 for x, y in zip(n, f) if x == 0 and y == 1)
            c = sum(1 for x, y in zip(n, f) if x == 1 and y == 0)
            pv = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
            pn = f"{np.mean(n):.2f}"
            mc = f"+{b} / -{c}, p={pv:.3f}"
        else:
            pn, mc = "n/a", "n/a"
        rows.append([t, pn, f"{np.mean(f):.2f} [{lo:.2f}, {hi:.2f}]", mc])
    lo, hi = boot_mean(fin)
    rows.append(
        [
            "**mean**",
            f"{np.mean([np.mean(x) for x in nul]):.2f}" if nul else "n/a",
            f"{np.mean([np.mean(x) for x in fin]):.2f} [{lo:.2f}, {hi:.2f}] (resamples instances only; five tasks are too few to generalise across tasks)",
            "",
        ]
    )
    table(
        f"{name}: success after 520 episodes with Wilson 95% intervals (20 instances), paired test against unsteered (instances fixed by the task; improved / worsened, exact two-sided McNemar)",
        rows,
        ["task", "unsteered", "final [95% CI]", "paired change"],
    )

rows = []
for mode, tasks in (("test", HELD), ("ood", KT)):
    for t in tasks:
        r = load(mode, t)
        i = int(r["BASE"]["retrieved"])
        log = r["logB"]
        first = r["BASE"]["first_success"]
        rows.append(
            [
                t,
                FAMS[i],
                f"{r['BASE']['sel_eval']:.2f}",
                first if first is not None else "never",
                f"{sum(e['o'][5] > 0 for e in log)}/{len(log)}",
            ]
        )
table(
    "Retrieval: which training family's context was selected, and how often adaptation episodes succeeded",
    rows,
    [
        "task",
        "retrieved bank vector (family)",
        "success of retrieved vector (eval)",
        "first successful adaptation episode",
        "adaptation episodes with success",
    ],
)

rows = []
for mode, tasks in (("test", HELD), ("ood", KT)):
    for t in tasks:
        o = np.array([e["o"] for e in load(mode, t)["logB"]])
        late = o[-100:]
        early = o[:104]
        m = (
            lambda a: " / ".join(f"{x:.2f}" for x in a[:, :5].mean(0))
            + f" ; success {a[:, 5].mean():.2f}"
        )
        rows.append([t, m(early), m(late)])
table(
    "Failure stages: mean of (reached object, lifted, goal progress, held, carry progress) ; success rate, for scan episodes (first 104) and the last 100 episodes",
    rows,
    ["task", "scan", "last 100"],
)


def load_ab(arm, t):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{AB}/{arm}_{t}_s*.json"))]


rows = []
arms = ["MAIN", "RAND", "ES0", "SHUF", "LNO"]
for t in HELD:
    r = load("test", t)
    cells = []
    for a in arms:
        L = [x for x in load_ab(a, t) if "final" in x]
        if a == "MAIN":
            L = [dict(final=r["BASE"]["final"], seed=0)] + [
                x for x in L if x["seed"] != 0
            ]
        cells.append(
            " / ".join(f"{x['final']:.2f}" for x in sorted(L, key=lambda z: z["seed"]))
            or "-"
        )
    O = load_ab("ORACLE", t)
    cells.append(
        f"{O[0]['oracle']:.2f} (bank vector {FAMS[O[0]['oracle_best']]})" if O else "-"
    )
    rows.append([t, f"{r['null_eval']:.2f}"] + cells)
table(
    "Controlled comparisons: final success (520 episodes, same 20 instances); one value per search seed",
    rows,
    [
        "task",
        "unsteered",
        "MAIN (shipped system), seeds",
        "random search",
        "ES from null, no retrieval",
        "shuffled success",
        "retrieved family removed",
        "oracle bank vector",
    ],
)
mains = {
    t: [load("test", t)["BASE"]["final"]]
    + [x["final"] for x in load_ab("MAIN", t) if x["seed"] != 0 and "final" in x]
    for t in HELD
}
if any(len(v) > 1 for v in mains.values()):
    rows = [
        [
            t,
            len(v),
            f"{np.mean(v):.2f}",
            f"{np.std(v, ddof=1):.2f}" if len(v) > 1 else "-",
        ]
        for t, v in mains.items()
    ]
    k = min(len(v) for v in mains.values())
    per_seed = [np.mean([v[i] for v in mains.values()]) for i in range(k)]
    rows.append(
        [
            "**mean over tasks, per seed**",
            k,
            f"{np.mean(per_seed):.2f}",
            f"{np.std(per_seed, ddof=1):.2f}" if k > 1 else "-",
        ]
    )
    table(
        "Search-seed variability of the shipped system",
        rows,
        ["task", "seeds", "mean final", "std over seeds"],
    )
open(f"{ROOT}/docs/analysis.md", "w").write(
    "# Analysis tables (generated by src/analysis.py)\n" + "\n".join(out) + "\n"
)
print("\n".join(out))
