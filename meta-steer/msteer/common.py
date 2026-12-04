"""Shared loading of the frozen base policy, normaliser, reference proxy and per-family proxy bank (all frozen)."""
import os, torch
from msteer import flow, envs

def load_models():
    c = torch.load(os.path.join(envs.ROOT, "cache", "base.pt"), weights_only=False)
    net = flow.FlowNet(); net.load_state_dict(c["net"]); net.eval(); nrm = flow.Normalizer.from_state(c["norm"])
    P = torch.load(os.path.join(envs.ROOT, "cache", "proxies.pt"), weights_only=False)
    ref = flow.FlowNet(hidden=128, depth=3); ref.load_state_dict(P["ref"]); ref.eval(); bank = {}
    for k, sd in P["bank"].items():
        m = flow.FlowNet(hidden=128, depth=3); m.load_state_dict(sd); m.eval(); bank[k] = m
    for p in list(net.parameters()) + list(ref.parameters()) + [q for m in bank.values() for q in m.parameters()]: p.requires_grad_(False)
    return net, nrm, ref, bank

def load_latent(tag=""):
    from msteer.latent import LatentFlowNet
    c = torch.load(os.path.join(envs.ROOT, "cache", f"latent{tag}.pt"), weights_only=False)
    if c.get("arch") == "film":                   # section O variant; checkpoints without "arch" load exactly as before
        from msteer.latent_film import LatentFiLMNet as LatentFlowNet
    net = LatentFlowNet(dz=c["dz"], hidden=c["hidden"], depth=3); net.load_state_dict(c["net"]); net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    return net, c["E"], list(c["names"]), c["rms"]
