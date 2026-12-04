"""Post-hoc diagnostic (declared as post-hoc in exp_log): how informative is Meta-World's dense reward for the unsteered base policy?
For each family, 20 full-length episodes on adaptation instances: dense return (mean, SD), minimum hand-to-object distance, fraction of episodes in which obj1 moved > 2 cm.
usage: python scripts/13_reward_flatness.py"""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, pandas as pd
from msteer import flow, envs
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
net = flow.FlowNet(); net.load_state_dict(c["net"]); net.eval(); nrm = flow.Normalizer.from_state(c["norm"])
tasks = envs.load_tasks()
HARD = ["pick-place-v3", "pick-place-wall-v3", "shelf-place-v3", "stick-pull-v3", "stick-push-v3", "lever-pull-v3", "pick-out-of-hole-v3", "coffee-push-v3"]
REF = ["soccer-v3", "push-back-v3", "basketball-v3", "handle-pull-v3", "peg-unplug-side-v3"]
rows = []
for name in HARD + REF:
    _, pool = envs.eval_and_adapt_tasks(name, tasks, 20); R, D, M, S = [], [], [], []
    for j in range(20):
        r = envs.run_episode(name, pool[j % len(pool)], flow.FlowPolicy(net, nrm, seed=77 + j), seed=j, record=True)
        O = r["obs"]; d = np.linalg.norm(O[:, 0:3] - O[:, 4:7], axis=1)
        R.append(r["rew_sum"]); D.append(d.min()); M.append(np.linalg.norm(O[:, 4:7] - O[0, 4:7], axis=1).max() > 0.02); S.append(r["success"])
    rows.append(dict(family=name.replace("-v3", ""), kind="hard" if name in HARD else "covered", succ=np.mean(S), ret_mean=np.mean(R), ret_sd=np.std(R),
                     min_hand_obj_dist_mean=np.mean(D), obj_moved_frac=np.mean(M)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).round(3).to_csv(os.path.join(envs.ROOT, "out", "reward_flatness.csv"), index=False)
