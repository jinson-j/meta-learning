"""Controlled comparisons for the reported system: other search seeds, random search, ES without retrieval, shuffled-success control, leave-nearest-out bank, oracle bank.
usage: python src/baselines.py WORKERS [ARM:TASK:SEED ...]   (no jobs given: the default queue over the 5 held-out tasks)"""

import sys, os, json, copy, time

child = sys.argv[1:2] == ["test"]
jobs_arg = [] if child else sys.argv[2:]
W = 2 if child or len(sys.argv) < 2 else int(sys.argv[1])
sys.argv = ["evaluate.py", "test", "x", "1"]
import numpy as np, torch
from multiprocessing import get_context
import evaluate as ev
from msteer import zlearn2

OUT = f"{ev.ROOT}/results/ablations"
os.makedirs(OUT, exist_ok=True)
TASKS = [
    "box-close-v3",
    "door-lock-v3",
    "door-unlock-v3",
    "hand-insert-v3",
    "bin-picking-v3",
]


def retrieval(sy, seed, Ew):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    log = []

    def runner(v, task, s):
        i = next(k for k, t in enumerate(sy.pool) if t is task)
        s_, o = sy.run(v, i, s)
        log.append(dict(v=v.tolist(), ti=i, seed=int(s), o=o.tolist()))
        return s_, 0.0

    best, n_ret, _ = zlearn2.retrieve(sy.pool, runner, Ew, rng, dense_round=0.01)
    return best, n_ret, copy.deepcopy(rng.bit_generator.state), log


def summarize(res, ck, log, n_ret, v0_eval):
    res.update(
        sel_eval=v0_eval,
        mid=float(np.mean(ck["mid"]["per"])) if "mid" in ck else None,
        final=float(np.mean(ck["final"]["per"])),
        per_final=ck["final"]["per"],
        first_success=next((i for i, e in enumerate(log) if e["o"][5] > 0), None),
        n_sel=n_ret,
    )


def run_es(sy, v0, n0, state, log):
    return ev.es(sy, v0, "success", log, n0, state, "ABL")


def job(spec):
    arm, task, seed = spec.split(":")
    seed = int(seed)
    p = f"{OUT}/{arm}_{task}_s{seed}.json"
    if os.path.exists(p):
        return spec, "cached"
    torch.set_num_threads(1)
    ev.enable_envs()
    sy = ev.Sys(task)
    t0 = time.time()
    res = dict(arm=arm, task=task, seed=seed)
    Ew = sy.Ew
    shipped = json.load(open(f"{ev.ROOT}/results/test/{task}.json"))
    if arm == "MAIN":
        best, n_ret, st, log = retrieval(sy, seed, Ew)
        v = Ew[best].clone()
        ck = run_es(sy, v, n_ret, st, log)
        summarize(res, ck, log, n_ret, float(sy.evf(v).mean()))
        res.update(
            retrieved=int(best),
            matches_shipped=bool(
                seed == 0 and ck["final"]["per"] == shipped["BASE"]["per_final"]
            ),
        )
    elif arm == "LNO":
        r = int(shipped["BASE"]["retrieved"])
        null_row = len(Ew) - 1
        if r == null_row:
            res.update(skipped="retrieved the null vector")
        else:
            keep = [i for i in range(len(Ew)) if i != r]
            E2 = Ew[keep]
            best, n_ret, st, log = retrieval(sy, seed, E2)
            v = E2[best].clone()
            ck = run_es(sy, v, n_ret, st, log)
            summarize(res, ck, log, n_ret, float(sy.evf(v).mean()))
            res.update(removed=r, retrieved=int(keep[best]))
    elif arm == "ES0":
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        log = []
        v = torch.zeros(sy.DZ + 1)
        ck = run_es(sy, v, 0, copy.deepcopy(rng.bit_generator.state), log)
        summarize(res, ck, log, 0, float(sy.evf(v).mean()))
    elif arm == "SHUF":
        best, n_ret, st, log = retrieval(sy, seed, Ew)
        v = Ew[best].clone()
        g = np.random.default_rng(seed + 777)
        orig = ev.centered_ranks
        ev.centered_ranks = lambda S, D, eps: orig(
            list(g.permutation(np.asarray(S))), D, eps
        )
        try:
            ck = run_es(sy, v, n_ret, st, log)
        finally:
            ev.centered_ranks = orig
        summarize(res, ck, log, n_ret, float(sy.evf(v).mean()))
    elif arm == "RAND":
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        n = 0
        best_v, best_s, wins = torch.zeros(sy.DZ + 1), -1, 0
        cand = []
        while n < ev.BUDGET:
            v = ev.SIGMA * torch.randn(
                sy.DZ + 1,
                generator=torch.Generator().manual_seed(int(rng.integers(1 << 30))),
            )
            s_, _ = sy.run(v, int(rng.integers(len(sy.pool))), 30_000 + n)
            n += 1
            wins += int(s_ > 0)
            if s_ > 0:
                cand.append(v)
        pick = cand[int(rng.integers(len(cand)))] if cand else torch.zeros(sy.DZ + 1)
        per = sy.evf(pick).tolist()
        res.update(
            final=float(np.mean(per)),
            per_final=per,
            adaptation_successes=wins,
            n_sel=ev.BUDGET,
        )
    elif arm == "ORACLE":
        per = [sy.evf(Ew[i]).tolist() for i in range(len(Ew))]
        m = [float(np.mean(x)) for x in per]
        res.update(
            bank_means=m,
            oracle_best=int(np.argmax(m)),
            oracle=float(max(m)),
            null=m[-1],
            retrieved_shipped=int(shipped["BASE"]["retrieved"]),
        )
    res["secs"] = round(time.time() - t0)
    json.dump(res, open(p, "w"))
    return (
        spec,
        f"{arm} {task} s{seed}: "
        + (
            f"final {res['final']:.2f}"
            if "final" in res
            else f"oracle {res.get('oracle')}"
        )
        + f" ({res['secs']}s)",
    )


DEFAULT = (
    ["MAIN:door-unlock-v3:0"]
    + [f"MAIN:{t}:{s}" for s in (1, 2) for t in TASKS]
    + [f"{a}:{t}:0" for a in ("RAND", "ES0", "SHUF", "LNO") for t in TASKS]
    + [f"MAIN:{t}:3" for t in TASKS]
    + [f"ORACLE:{t}:0" for t in TASKS]
)

if __name__ == "__main__":
    with get_context("spawn").Pool(W) as pool:
        for spec, msg in pool.imap_unordered(job, jobs_arg or DEFAULT, chunksize=1):
            print(msg, flush=True)
