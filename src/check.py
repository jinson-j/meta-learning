import sys, os, json

what = sys.argv[1]
W = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 2

HELD = [
    "bin-picking-v3",
    "box-close-v3",
    "door-lock-v3",
    "door-unlock-v3",
    "hand-insert-v3",
]
KT = [
    "kt-mug-shelf",
    "kt-plate-shelf",
    "kt-mug-plate",
    "kt-mug-drawer",
    "kt-open-and-stow",
]


def mode_of(t):
    return "test" if t in HELD else "ood" if t.startswith("kt-") else "train"


mode = what if what in ("test", "ood") else mode_of(what)
tasks = HELD if what == "test" else KT if what == "ood" else [what]
sys.argv = ["evaluate.py", mode, "x", "1"]

import evaluate as ev
from multiprocessing import get_context


def work(task):
    out = f"{ev.ROOT}/runs/{mode}"
    os.makedirs(out, exist_ok=True)
    ev.OUT = out
    p = f"{out}/{task}.json"
    if os.path.exists(p):
        os.remove(p)
    ev.job(task)
    return task, json.load(open(p))


def summ(r):
    return "null %.2f | retrieval %.2f | final %.2f" % (
        r["null_eval"],
        r["BASE"]["sel_eval"],
        r["BASE"]["final"],
    )


if __name__ == "__main__":
    if len(tasks) == 1:
        results = [work(tasks[0])]
    else:
        with get_context("spawn").Pool(min(W, len(tasks))) as pool:
            results = list(pool.imap_unordered(work, tasks))
    for task, new in results:
        print(f"{task}\n  fresh run : {summ(new)}")
