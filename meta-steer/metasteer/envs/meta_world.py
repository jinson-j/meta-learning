"""Meta-World ML45 environment layer (goal-observable, horizon set by the caller).

Observation layout (39-d): [0:3] hand pos, [3] gripper opening, [4:7] obj1 pos, [7:11] obj1 quat, [11:14] obj2 pos, [14:18] obj2 quat,
[18:36] previous frame of the above, [36:39] goal. Success is `info["success"] > 0` at any step.

Known quirk (ported from the research testbed): after `set_task`, the env's cached `sawyer_observation_space` must be dropped, otherwise the first
`step()` clips the goal slot to the (hidden-goal) space and the goal reads as zeros."""
from __future__ import annotations
import os, pickle, zlib
import numpy as np
from metasteer.data import heldout
from metasteer.data.splits import HELDOUT_NAMES

OBS_DIM, ACT_DIM = 39, 4


def make_env(name, split="train"):
    """Construct a fresh env object (no task set yet). Used by simulator workers. Access control for split='test' is enforced by the caller
    (RolloutEngine / load_tasks), because worker processes cannot hold the capability token."""
    from metaworld.env_dict import ML45_V3
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    return ML45_V3[split][name]()


def reset_env(env, task, seed=0):
    """Install a task instance with the goal visible, reset, return (env, obs float32)."""
    env._partially_observable = True            # match the task data so set_task skips its cache-invalidation path
    env.set_task(task)
    env._partially_observable = False           # goal visible in obs[36:39] (set AFTER set_task, which overwrites the flag)
    env.__dict__.pop("sawyer_observation_space", None)   # step() clips obs to this cached space; rebuild it with the goal visible
    obs, _ = env.reset(seed=seed)
    return env, obs.astype(np.float32)


def load_tasks(split="train", cache_dir="cache", task_seed=0, token=None):
    """dict family -> list of 50 task instances. split='test' (the real held-out families) needs a HeldoutToken."""
    if split == "test":
        heldout.require(token)
    elif split != "train":
        raise ValueError(split)
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"tasks_{split}_s{task_seed}.pkl")
    if not os.path.exists(path):
        import metaworld
        b = metaworld.ML45(seed=task_seed)
        lst = b.train_tasks if split == "train" else b.test_tasks
        by = {}
        for t in lst:
            by.setdefault(t.env_name, []).append(t)
        with open(path, "wb") as f:
            pickle.dump(by, f)
    with open(path, "rb") as f:
        by = pickle.load(f)
    if split == "train":
        assert not (set(by) & set(HELDOUT_NAMES)), "train task cache contains held-out families"
    return by


def eval_adapt_split(name, tasks, n_eval=20):
    """Fixed per-family split of the task instances: the first n_eval of a name-seeded permutation are EVALUATION instances (identical for every
    condition, so comparisons are paired); the rest are ADAPTATION instances. No instance is ever used for both."""
    perm = np.random.default_rng(zlib.crc32(("eval-" + name).encode())).permutation(len(tasks))
    return [tasks[i] for i in perm[:n_eval]], [tasks[i] for i in perm[n_eval:]]
