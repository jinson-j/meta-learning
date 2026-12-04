"""ML45 environment layer for meta-steer. TRAIN families only; the 5 held-out families are not loadable here.
Goal-observable (obs[36:39] = goal), following the convention METTA reports for ML10/ML45; horizon 200; success = any step with info["success"] > 0."""
import os, pickle, numpy as np
import metaworld
from metaworld.env_dict import ML45_V3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HORIZON = 200
OBS_DIM, ACT_DIM = 39, 4

def train_names():
    return sorted(ML45_V3["train"].keys())

def stem(name):
    t = name.replace("-v3", "").split("-")[0]
    return "assem" if t in ("assembly", "disassemble") else t

def make_splits(seed=0, nQ=9, nU=9):
    """Stem-grouped family split. Q: reserve, never used by any component. U: pool families the base never sees.
    B: base families (demos for base + reference/task proxies). Whole stems go to one bucket so near-duplicates do not straddle buckets."""
    names = train_names(); stems = sorted({stem(n) for n in names})
    perm = list(np.random.default_rng(seed).permutation(stems))
    buckets = {"Q": [], "U": [], "B": []}; cur = "Q"
    for s in perm:
        fams = [n for n in names if stem(n) == s]
        if cur == "Q" and len(buckets["Q"]) >= nQ: cur = "U"
        if cur == "U" and len(buckets["U"]) >= nU: cur = "B"
        buckets[cur] += fams
    return {k: sorted(v) for k, v in buckets.items()}

def _cache_path():
    return os.path.join(ROOT, "cache", "tasks_train_s0.pkl")

def load_tasks():
    p = _cache_path()
    if not os.path.exists(p):
        b = metaworld.ML45(seed=0)
        by = {}
        for t in b.train_tasks:
            by.setdefault(t.env_name, []).append(t)
        with open(p, "wb") as f:
            pickle.dump(by, f)
    with open(p, "rb") as f:
        return pickle.load(f)

_ENVS = {}
def get_env(name):
    if name not in _ENVS:
        _ENVS[name] = ML45_V3["train"][name]()
    return _ENVS[name]

def reset(name, task, seed=0):
    env = get_env(name)
    env._partially_observable = True            # match the task data so set_task skips its cache-invalidation path
    env.set_task(task)
    env._partially_observable = False           # goal visible in obs[36:39] (set AFTER set_task, which overwrites the flag)
    env.__dict__.pop("sawyer_observation_space", None)   # step() clips obs to this cached space; rebuild it with the goal visible
    obs, _ = env.reset(seed=seed)
    return env, obs.astype(np.float32)

def run_episode(name, task, policy, T=HORIZON, seed=0, record=False, stop_after_success=None):
    """policy: object with .reset() and .act(obs) -> (4,) action in [-1,1]. Returns dict(success, t_success, rew_sum, [obs, act, rew])."""
    env, obs = reset(name, task, seed)
    policy.reset()
    succ, tsucc, rsum = 0, -1, 0.0
    O, A, R = [obs], [], []
    for t in range(T):
        a = np.clip(policy.act(obs), -1, 1).astype(np.float32)
        obs, r, te, tr, info = env.step(a)
        obs = obs.astype(np.float32)
        rsum += float(r)
        if record:
            A.append(a); R.append(float(r)); O.append(obs)
        if info.get("success", 0) > 0 and not succ:
            succ, tsucc = 1, t
        if stop_after_success is not None and succ and t - tsucc >= stop_after_success:
            break
    out = dict(success=succ, t_success=tsucc, rew_sum=rsum)
    if record:
        out.update(obs=np.stack(O[:len(A) + 1]), act=np.stack(A), rew=np.array(R, np.float32))
    return out

def eval_and_adapt_tasks(name, tasks, n_eval=20):
    """Fixed per-family split of the 50 task instances: the first n_eval of a seeded permutation are EVALUATION instances (shared by every
    condition so comparisons are paired); the rest are ADAPTATION instances. No instance is ever used for both."""
    import zlib
    perm = np.random.default_rng(zlib.crc32(("eval-" + name).encode())).permutation(len(tasks[name]))
    return [tasks[name][i] for i in perm[:n_eval]], [tasks[name][i] for i in perm[n_eval:]]
