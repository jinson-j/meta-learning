"""Per-instance success of the unsteered policy on the 20 evaluation instances of every reported task (for paired tests)."""

import sys, os, json

sys.argv = ["evaluate.py", "test", "x", "1"]
import torch, evaluate as ev

torch.set_num_threads(1)
OUT = f"{ev.ROOT}/results/ablations"
os.makedirs(OUT, exist_ok=True)
for mode, tasks in (
    (
        "test",
        [
            "box-close-v3",
            "door-lock-v3",
            "door-unlock-v3",
            "hand-insert-v3",
            "bin-picking-v3",
        ],
    ),
    (
        "ood",
        [
            "kt-mug-plate",
            "kt-mug-shelf",
            "kt-mug-drawer",
            "kt-plate-shelf",
            "kt-open-and-stow",
        ],
    ),
):
    ev.MODE = mode
    for t in tasks:
        p = f"{OUT}/NULL_{t}.json"
        if os.path.exists(p):
            continue
        ev.enable_envs()
        sy = ev.Sys(t)
        per = sy.evf(torch.zeros(sy.DZ + 1)).tolist()
        json.dump(dict(task=t, per=per), open(p, "w"))
        print(t, sum(per) / len(per), flush=True)
