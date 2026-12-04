"""Smoke test for a fresh checkout (~1 min on CPU, first run builds the task cache). Checks: goal is visible at reset AND after steps, scripted experts succeed on 3 families,
split sizes, and (if cache/base.pt exists) that the base policy runs. usage: python scripts/00_smoke.py"""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from msteer import envs
from metaworld.policies import ENV_POLICY_MAP

sp = envs.make_splits(); print("splits:", {k: len(v) for k, v in sp.items()}); assert (len(sp["Q"]), len(sp["U"]), len(sp["B"])) == (9, 10, 26)
tasks = envs.load_tasks(); assert len(tasks) == 45 and all(len(v) == 50 for v in tasks.values())
env, obs = envs.reset("push-v3", tasks["push-v3"][0], 0); g0 = obs[36:39].copy(); assert np.abs(g0).sum() > 0, "goal not visible at reset"
for _ in range(3): o, *_ = env.step(np.zeros(4, np.float32))
assert np.allclose(o[36:39], g0, atol=1e-5), "goal slot changes/zeroes after step (observation-space cache bug)"; print("goal visible at reset and after steps:", np.round(g0, 3))
class Exp:
    def __init__(s, n): s.p = ENV_POLICY_MAP[n]()
    def reset(s): pass
    def act(s, o): return s.p.get_action(o.astype(np.float64))
ok = [envs.run_episode(n, tasks[n][0], Exp(n), seed=0)["success"] for n in ("reach-v3", "door-open-v3", "push-v3")]; print("expert success reach/door-open/push:", ok); assert sum(ok) >= 2
p = os.path.join(envs.ROOT, "cache", "base.pt")
if os.path.exists(p):
    import torch; from msteer import flow
    c = torch.load(p, weights_only=False); net = flow.FlowNet(); net.load_state_dict(c["net"])
    r = envs.run_episode("reach-v3", tasks["reach-v3"][0], flow.FlowPolicy(net, flow.Normalizer.from_state(c["norm"])), seed=0, stop_after_success=0); print("base policy on reach-v3:", r["success"], r["t_success"])
print("SMOKE OK")
