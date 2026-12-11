"""Quick install check: loads the checkpoints and rolls out two vectors on 3 held-out episodes."""

import sys

sys.argv = ["evaluate.py", "test", "door-unlock-v3", "1"]
import evaluate as ev, torch

torch.set_num_threads(2)
ev.enable_envs()
sy = ev.Sys("door-unlock-v3")
for name, k in (("null", len(sy.Ew) - 1), ("bank vector 0", 0)):
    s = [
        ev.envs.run_episode(
            sy.name, tk, sy.pol(sy.Ew[k], 1000 + j), seed=j, stop_after_success=0
        )["success"]
        for j, tk in enumerate(sy.ev[:3])
    ]
    print(f"{name}: success flags on 3 instances = {s}")
print("smoke test finished")
