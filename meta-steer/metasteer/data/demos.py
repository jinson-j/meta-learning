"""Expert demonstrations (TRAINING TIME ONLY) and their loading.

Collection: Meta-World's scripted experts act in the env with Gaussian action noise added to the EXECUTED action while the stored label is the CLEAN
expert action (DART-style noise injection: the data covers off-nominal states with corrective labels). Only successful episodes are kept and each is
truncated `tail` steps after its first success. No expert and no demo is ever used at test time or inside the meta-loop."""
from __future__ import annotations
import os, time, zlib
import numpy as np
from metasteer.envs import meta_world


def demo_path(demo_dir, family):
    return os.path.join(demo_dir, f"demos_{family}.npz")


def collect_family(args):
    """Worker-friendly (picklable args). args = dict(name, tasks, n_per, cap, noise, tail, horizon, seed, out_path). Returns summary dict."""
    from metaworld.policies import ENV_POLICY_MAP
    name, out = args["name"], args["out_path"]
    if os.path.exists(out):
        return dict(name=name, skipped=True)
    rng = np.random.default_rng([int(args["seed"]), zlib.crc32(name.encode())])
    env = meta_world.make_env(name, "train")
    tasks, n_per, cap, noise, tail, T = args["tasks"], args["n_per"], args["cap"], args["noise"], args["tail"], args["horizon"]
    O, A, E, Tt, kept, tried, t0 = [], [], [], [], 0, 0, time.time()
    while kept < n_per and tried < cap:
        tk = tasks[int(rng.integers(len(tasks)))]
        expert = ENV_POLICY_MAP[name]()
        env, obs = meta_world.reset_env(env, tk, seed=int(rng.integers(1 << 30)))
        obs_l, lab_l, succ, tsucc = [obs], [], False, -1
        for t in range(T):
            lab = np.clip(expert.get_action(obs.astype(np.float64)), -1, 1).astype(np.float32)
            lab_l.append(lab)
            act = np.clip(lab + noise * rng.standard_normal(4).astype(np.float32), -1, 1).astype(np.float32)
            obs, _r, _te, _tr, info = env.step(act)
            obs = obs.astype(np.float32); obs_l.append(obs)
            if info.get("success", 0) > 0 and not succ:
                succ, tsucc = True, t
            if succ and t - tsucc >= tail:
                break
        tried += 1
        if not succ:
            continue
        L = min(tsucc + 1 + tail, len(lab_l))
        O.append(np.stack(obs_l[:L])); A.append(np.stack(lab_l[:L])); E.append(np.full(L, kept)); Tt.append(np.arange(L)); kept += 1
    if kept == 0:
        return dict(name=name, kept=0, tried=tried, error="no successful demo episode")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, obs=np.concatenate(O), act=np.concatenate(A), ep=np.concatenate(E), t=np.concatenate(Tt), tried=tried, kept=kept, tail=tail)
    return dict(name=name, kept=kept, tried=tried, steps=int(sum(len(o) for o in O)), secs=round(time.time() - t0, 1))


def load_demos(demo_dir, families, val_eps_per_family=5):
    """Pool the demos of `families`. Arrays are per step. 'fam' = index into `families`; 'isval' marks the last `val_eps_per_family` episodes of each family;
    'succ_step' = global index of the first-success step of the step's own episode (episodes are truncated `tail` steps after success). Also reads the
    research testbed's files (no 'tail' key -> 10)."""
    out = {k: [] for k in ("obs", "act", "ep", "fam", "isval", "succ_step")}
    off, base = 0, 0
    for fi, name in enumerate(families):
        d = np.load(demo_path(demo_dir, name))
        ep, tail = d["ep"], int(d["tail"]) if "tail" in d.files else 10
        nep = int(ep.max()) + 1
        starts = np.nonzero(np.diff(ep, prepend=-1) != 0)[0]
        ends = np.append(starts[1:], len(ep))
        succ = np.empty(len(ep), np.int64)
        for s, e in zip(starts, ends):
            succ[s:e] = base + s + max(0, (e - s) - 1 - tail)              # first-success step of this episode (global index)
        out["obs"].append(d["obs"]); out["act"].append(d["act"]); out["ep"].append(ep + off); out["fam"].append(np.full(len(ep), fi))
        out["isval"].append(ep >= nep - val_eps_per_family); out["succ_step"].append(succ)
        off += nep; base += len(ep)
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["families"] = list(families)
    return out
