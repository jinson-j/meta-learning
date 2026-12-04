"""Section O (FiLM variant of scripts/16, otherwise identical). E1: latent-conditioned steering proxy f(obs, x, t; z) trained on pooled B demos with per-family contexts + null context (dropout). usage: python scripts/16_train_latent.py [hidden] [steps] [tag]"""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs
from msteer.latent import fm_loss_z
from msteer.latent_film import LatentFiLMNet as LatentFlowNet
from msteer.data import load_demos

hidden = int(sys.argv[1]) if len(sys.argv) > 1 else 256; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 12000; tag = sys.argv[3] if len(sys.argv) > 3 else ""
_ts = int(os.environ.get("MS_TRAIN_SEED", "0")); torch.manual_seed(_ts); np.random.seed(_ts)
c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False); nrm = flow.Normalizer.from_state(c["norm"])
D = load_demos(val_eps_per_family=0); chunks = torch.from_numpy(flow.make_chunks(D["act"], D["ep"])); on = torch.from_numpy(nrm(D["obs"]))
fams = D["families"]; fam = torch.from_numpy(D["fam"]); DZ = 16
net = LatentFlowNet(dz=DZ, hidden=hidden, depth=3); E = torch.nn.Parameter(torch.randn(len(fams), DZ))
print("params", sum(p.numel() for p in net.parameters()), "families", len(fams), "samples", len(on), flush=True)
opt = torch.optim.AdamW([dict(params=net.parameters(), weight_decay=1e-4), dict(params=[E], weight_decay=0.0)], 1e-3)
t0 = time.time(); bs = 512
for s in range(steps):
    lr = 1e-3 * 0.5 * (1 + np.cos(np.pi * s / steps)) + 1e-5
    for g in opt.param_groups: g["lr"] = lr
    idx = torch.randint(len(on), (bs,)); zk = E[fam[idx]]; u = torch.rand(bs)
    z = torch.where((u < 0.5)[:, None], zk + 0.2 * torch.randn_like(zk), torch.where((u < 0.8)[:, None], (0.3 + 0.7 * torch.rand(bs, 1)) * zk, zk))
    z = torch.where((torch.rand(bs) < 0.2)[:, None], torch.zeros_like(z), z)          # null context
    l = fm_loss_z(net, on[idx], chunks[idx], z); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if (s + 1) % 2000 == 0:
        with torch.no_grad():
            torch.manual_seed(5); vi = torch.randint(len(on), (8192,)); zz = E[fam[vi]]
            lm = float(fm_loss_z(net, on[vi], chunks[vi], zz)); ln = float(fm_loss_z(net, on[vi], chunks[vi], torch.zeros_like(zz))); torch.manual_seed(s)
        print(f"step {s+1} train {float(l):.4f} | eval loss with own context {lm:.4f} vs null context {ln:.4f} | {time.time()-t0:.0f}s", flush=True)
Ek = E.detach(); rms = float(Ek.pow(2).mean().sqrt()); print("context rms per dim", round(rms, 3), "mean norm", round(float(Ek.norm(dim=1).mean()), 3))
torch.save(dict(net=net.state_dict(), E=Ek, names=fams, dz=DZ, hidden=hidden, rms=rms, arch="film"), os.path.join(envs.ROOT, "cache", f"latent{tag}.pt")); print("saved")
