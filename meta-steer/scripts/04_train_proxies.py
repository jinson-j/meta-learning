"""E3: reference proxy on pooled B demos; per-family task proxies fine-tuned from the reference. Small flow nets (hidden 128 x 3)."""
import sys, os, time, warnings, copy
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs
from msteer.data import load_demos

torch.manual_seed(0)
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False); nrm = flow.Normalizer.from_state(c["norm"])
D = load_demos(val_eps_per_family=0); chunks = torch.from_numpy(flow.make_chunks(D["act"], D["ep"])); on = torch.from_numpy(nrm(D["obs"]))
fams = D["families"]; fam = torch.from_numpy(D["fam"])

def fit(net, idx_pool, steps, bs, lr):
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4); l = None
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * s / steps)) + 1e-5
        idx = idx_pool[torch.randint(len(idx_pool), (bs,))]
        l = flow.fm_loss(net, on[idx], chunks[idx]); opt.zero_grad(); l.backward(); opt.step()
    return float(l)

ref = flow.FlowNet(hidden=128, depth=3); allidx = torch.arange(len(on)); t0 = time.time()
print("params per proxy", sum(p.numel() for p in ref.parameters()))
print("reference loss", round(fit(ref, allidx, 6000, 512, 1e-3), 4), f"{time.time()-t0:.0f}s", flush=True)
bank = {}
for fi, name in enumerate(fams):
    net = copy.deepcopy(ref); idx = torch.nonzero(fam == fi).flatten()
    l = fit(net, idx, 2000, 256, 5e-4); bank[name] = net.state_dict()
    print(f"task proxy {name:24s} loss {l:.4f}", flush=True)
torch.save(dict(ref=ref.state_dict(), bank=bank, families=fams), os.path.join(envs.ROOT, "cache", "proxies.pt"))
print("done", f"{time.time()-t0:.0f}s")
