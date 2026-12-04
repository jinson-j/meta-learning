"""D3: validate the FIXED family-agnostic potential against the scripted expert (diagnostic only, never a learning signal) before using it as a return.
Phi(s) = -|hand-obj1| - |obj1-goal| - [obj2 slot populated] |obj2-goal|. usage: python scripts/21_validate_potential.py"""
import sys, os, warnings, csv; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from msteer import flow, envs, common, returns
from metaworld.policies import ENV_POLICY_MAP
FAMS = ["pick-place-v3", "pick-place-wall-v3", "shelf-place-v3", "stick-pull-v3", "stick-push-v3", "lever-pull-v3", "pick-out-of-hole-v3", "coffee-push-v3", "coffee-pull-v3", "sweep-v3", "sweep-into-v3"]
base, nrm, ref, bank = common.load_models(); tasks = envs.load_tasks(); rows = []
class Expert:
    def __init__(self, name): self.p = ENV_POLICY_MAP[name]()
    def reset(self): pass
    def act(self, obs): return np.clip(self.p.get_action(obs.astype(np.float64)), -1, 1).astype(np.float32)
for name in FAMS:
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20); E, Bs = [], []
    for j, tk in enumerate(pool[:10]):
        e = envs.run_episode(name, tk, Expert(name), seed=j, record=True); E.append(returns.ep_metrics(e, returns.phi_slots))
        b = envs.run_episode(name, tk, flow.FlowPolicy(base, nrm, seed=j), seed=j, record=True); Bs.append(returns.ep_metrics(b, returns.phi_slots))
    es = np.array([m["success"] for m in E]); de = np.array([m["dphi"] for m in E]); db = np.array([m["dphi"] for m in Bs])
    up = float((de[es > 0] > 0).mean()) if (es > 0).any() else float("nan")
    valid = bool(es.mean() >= 0.8 and up >= 0.9 and de.mean() > db.mean())
    rows.append(dict(family=name, expert_success=es.mean(), expert_dphi=de.mean(), base_dphi=db.mean(), frac_expert_success_dphi_pos=up, base_success=np.mean([m["success"] for m in Bs]),
                     base_moved=np.mean([m["moved"] for m in Bs]), expert_moved=np.mean([m["moved"] for m in E]), valid=valid))
    print(f"{name:22s} expert succ {es.mean():.1f} dPhi {de.mean():+.3f} (>0 in {up:.2f} of its successes) | base succ {rows[-1]['base_success']:.1f} dPhi {db.mean():+.3f} | -> {'VALID' if valid else 'INVALID'}", flush=True)
with open(os.path.join(envs.ROOT, "out", "potential_validation.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
