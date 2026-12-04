"""E2: train the base flow policy on pooled B demos (no task id). Resumable. usage: python scripts/02_train_base.py [steps] [batch]"""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from msteer import flow, envs
from msteer.data import load_demos

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
bs = int(sys.argv[2]) if len(sys.argv) > 2 else 512
D = load_demos(); chunks = flow.make_chunks(D["act"], D["ep"])
tr = ~D["isval"]; nrm = flow.Normalizer(D["obs"][tr])
on = torch.from_numpy(nrm(D["obs"])); ct = torch.from_numpy(chunks)
tri = torch.from_numpy(np.flatnonzero(tr)); vai = torch.from_numpy(np.flatnonzero(~tr))
net = flow.FlowNet(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
ck = os.path.join(envs.ROOT, "cache", "base_ckpt.pt"); s0 = 0
if os.path.exists(ck):
    c = torch.load(ck, weights_only=False); net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); s0 = c["step"]; print("resumed at", s0)
torch.manual_seed(0 + s0)
def lr_at(s): return 1e-3 * 0.5 * (1 + np.cos(np.pi * s / steps)) + 1e-5
t0 = time.time()
for s in range(s0, steps):
    for g in opt.param_groups: g["lr"] = lr_at(s)
    idx = tri[torch.randint(len(tri), (bs,))]
    l = flow.fm_loss(net, on[idx], ct[idx]); opt.zero_grad(); l.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if (s + 1) % 1000 == 0:
        with torch.no_grad():
            torch.manual_seed(123); vi = vai[torch.randperm(len(vai))[:4096]]; vl = float(flow.fm_loss(net, on[vi], ct[vi]))
        print(f"step {s+1} train {float(l):.4f} val {vl:.4f} {time.time()-t0:.0f}s", flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=s + 1, norm=nrm.state()), ck)
torch.save(dict(net=net.state_dict(), norm=nrm.state(), step=steps), os.path.join(envs.ROOT, "cache", "base.pt"))
print("done")
