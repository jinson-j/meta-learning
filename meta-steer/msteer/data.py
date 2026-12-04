import glob, os, numpy as np
from msteer import envs

def load_demos(families=None, val_eps_per_family=5):
    """Pool demos of the given families (default: all B). Returns dict of train/val arrays + per-step family index. Val = last episodes of each family."""
    fams = families or envs.make_splits()["B"]
    out = {k: [] for k in ("obs", "act", "ep", "fam", "isval")}; off = 0
    for fi, name in enumerate(fams):
        d = np.load(os.path.join(envs.ROOT, "data", f"demos_{name}.npz")); ep = d["ep"]; nep = int(ep.max()) + 1
        out["obs"].append(d["obs"]); out["act"].append(d["act"]); out["ep"].append(ep + off); out["fam"].append(np.full(len(ep), fi))
        out["isval"].append(ep >= nep - val_eps_per_family); off += nep
    out = {k: np.concatenate(v) for k, v in out.items()}; out["families"] = fams
    return out
