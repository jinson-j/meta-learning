"""Print the headline tables from results/, or compare two result folders. usage: python src/verify.py [--compare A B]"""

import sys, os, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(d):
    return {
        os.path.basename(f)[:-5]: json.load(open(f))
        for f in sorted(glob.glob(os.path.join(d, "*.json")))
    }


def table(d, title):
    R = load(d)
    if not R:
        print(f"{title}: no results in {d}")
        return
    print(
        f"\n{title} ({len(R)} tasks)    null   retrieval   final   | learned-planner variant: retrieval final"
    )
    for n, r in R.items():
        print(
            f"  {n:18s} {r['null_eval']:5.2f}   {r['BASE']['sel_eval']:6.2f}    {r['BASE']['final']:6.2f}   |   {r['OURS']['sel_eval']:6.2f}   {r['OURS']['final']:6.2f}"
        )
    m = lambda g: np.mean([g(r) for r in R.values()])
    print(
        f"  {'MEAN':18s} {m(lambda r: r['null_eval']):5.2f}   {m(lambda r: r['BASE']['sel_eval']):6.2f}    {m(lambda r: r['BASE']['final']):6.2f}   |   {m(lambda r: r['OURS']['sel_eval']):6.2f}   {m(lambda r: r['OURS']['final']):6.2f}"
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        A, B = load(sys.argv[2]), load(sys.argv[3])
        same = True
        for n in sorted(set(A) & set(B)):
            a, b = A[n], B[n]
            d = [
                abs(a["null_eval"] - b["null_eval"]),
                abs(a["BASE"]["sel_eval"] - b["BASE"]["sel_eval"]),
                abs(a["BASE"]["final"] - b["BASE"]["final"]),
                abs(a["OURS"]["final"] - b["OURS"]["final"]),
            ]
            same &= max(d) < 1e-9
            print(
                f"  {n:18s} max |diff| over (null, retrieval, final, planner-final) = {max(d):.3f}"
            )
        print(
            "IDENTICAL to shipped results"
            if same
            else "differs from shipped results (small differences can come from a different CPU/BLAS/MuJoCo build)"
        )
    else:
        table(
            os.path.join(HERE, "..", "results", "test"),
            "Meta-World ML45 held-out test tasks",
        )
        table(
            os.path.join(HERE, "..", "results", "ood"),
            "Kitchen out-of-distribution tasks",
        )
