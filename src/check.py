"""Re-run tasks from scratch with the shipped checkpoint and compare every outcome with the shipped results.
usage: python src/check.py test | ood | TASK   [WORKERS]       (fresh runs go to runs/, results/ is never touched)"""
import sys, os, json
what = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 2
HELD = ["bin-picking-v3", "box-close-v3", "door-lock-v3", "door-unlock-v3", "hand-insert-v3"]; KT = ["kt-mug-shelf", "kt-plate-shelf", "kt-mug-plate", "kt-mug-drawer", "kt-open-and-stow"]
def mode_of(t): return "test" if t in HELD else "ood" if t.startswith("kt-") else "train"
mode = what if what in ("test", "ood") else mode_of(what); tasks = HELD if what == "test" else KT if what == "ood" else [what]
sys.argv = ["evaluate.py", mode, "x", "1"]
import evaluate as ev
from multiprocessing import get_context

def same(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in a if k in b for d in same(a[k], b[k], f"{path}/{k}")] + [f"{path}/{k} missing" for k in set(a) ^ set(b)]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return [f"{path} length"] if len(a) != len(b) else [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{path}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)): return [] if abs(a - b) <= 1e-6 else [f"{path}: {a} vs {b}"]
    return [] if a == b else [f"{path}: {a} vs {b}"]

def work(task):
    out = f"{ev.ROOT}/runs/{mode}"; os.makedirs(out, exist_ok=True); ev.OUT = out
    p = f"{out}/{task}.json"
    if os.path.exists(p): os.remove(p)
    _, line = ev.job(task); new = json.load(open(p)); ship = f"{ev.ROOT}/results/{mode}/{task}.json"
    if not os.path.exists(ship): return task, None, line, ["no shipped result to compare with"]
    old = json.load(open(ship)); skip = ("secs", "config_sha256")
    diffs = same({k: v for k, v in new.items() if k not in skip}, {k: v for k, v in old.items() if k not in skip})
    return task, not diffs, line, diffs

def summ(r): return "null %.2f | retrieval %.2f | final %.2f" % (r["null_eval"], r["BASE"]["sel_eval"], r["BASE"]["final"])

if __name__ == "__main__":
    if len(tasks) == 1: results = [work(tasks[0])]
    else:
        with get_context("spawn").Pool(min(W, len(tasks))) as pool: results = list(pool.imap_unordered(work, tasks))
    ok = True
    for task, passed, line, diffs in results:
        new = json.load(open(f"{ev.ROOT}/runs/{mode}/{task}.json")); ship = f"{ev.ROOT}/results/{mode}/{task}.json"
        print(f"{task}\n  fresh run : {summ(new)}")
        if os.path.exists(ship): print(f"  shipped   : {summ(json.load(open(ship)))}\n  differing fields: {len(diffs)}")
        for d in diffs[:5]: print("   ", d)
        ok &= bool(passed)
    sys.exit(0 if ok else 1)
