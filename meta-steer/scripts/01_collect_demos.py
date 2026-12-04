"""E1: expert demos on B families (training-time only). Executed action = expert + noise, label = clean expert action (DART-style).
usage: python scripts/01_collect_demos.py <shard> <nshards> [n_per_family] [attempt_cap]"""
import sys, os, time, warnings, zlib
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from msteer import envs
from metaworld.policies import ENV_POLICY_MAP

SIGMA, TAIL = 0.1, 10

class NoisyExpert:
    def __init__(self, name, rng):
        self.p = ENV_POLICY_MAP[name](); self.rng = rng; self.labels = []
    def reset(self): self.labels = []
    def act(self, obs):
        a = np.clip(self.p.get_action(obs.astype(np.float64)), -1, 1).astype(np.float32)
        self.labels.append(a)
        return np.clip(a + SIGMA * self.rng.standard_normal(4).astype(np.float32), -1, 1)

def main():
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    n_per = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    cap = int(sys.argv[4]) if len(sys.argv) > 4 else 220
    B = envs.make_splits()["B"]; mine = B[shard::nsh]
    tasks = envs.load_tasks(); os.makedirs(os.path.join(envs.ROOT, "data"), exist_ok=True)
    for name in mine:
        path = os.path.join(envs.ROOT, "data", f"demos_{name}.npz")
        if os.path.exists(path): continue
        rng = np.random.default_rng(zlib.crc32(name.encode())); t0 = time.time()
        O, A, E, T, kept, tried = [], [], [], [], 0, 0
        while kept < n_per and tried < cap:
            tk = tasks[name][int(rng.integers(len(tasks[name])))]
            pol = NoisyExpert(name, rng)
            r = envs.run_episode(name, tk, pol, seed=int(rng.integers(1 << 30)), record=True)
            tried += 1
            if not r["success"]: continue
            L = min(r["t_success"] + 1 + TAIL, len(r["act"]))
            O.append(r["obs"][:L]); A.append(np.stack(pol.labels)[:L]); E.append(np.full(L, kept)); T.append(np.arange(L)); kept += 1
        np.savez_compressed(path, obs=np.concatenate(O), act=np.concatenate(A), ep=np.concatenate(E), t=np.concatenate(T),
                            tried=tried, kept=kept)
        print(f"[{shard}] {name}: kept {kept}/{tried} eps, {sum(len(o) for o in O)} steps, {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
