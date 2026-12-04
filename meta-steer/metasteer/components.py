"""The trained pieces of the system bundled for use by the inner loop, meta-loop and evaluation, plus checkpoint locations."""
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Optional
import torch
from metasteer.models import flow as F, gate as GT, proposer as PH, proxy as PX
from metasteer.envs import rollout as RO, vec as V


@dataclass
class Components:
    cfg: object
    device: torch.device
    base: torch.nn.Module                 # frozen
    norm: object
    proxy: torch.nn.Module                # frozen unless meta.proxy_update
    bank: PX.ContextBank
    phi: Optional[torch.nn.Module] = None
    gate: Optional[torch.nn.Module] = None
    vec: Optional[V.VecMetaWorld] = None
    engine: Optional[RO.RolloutEngine] = None


def ckpt_paths(paths):
    c = paths["ckpt"]
    return dict(base=os.path.join(c, "base.pt"), base_resume=os.path.join(c, "base_resume.pt"), proxy=os.path.join(c, "proxy.pt"), proxy_meta=os.path.join(c, "proxy_meta.pt"),
                phi=os.path.join(c, "phi.pt"), phi_pre=os.path.join(c, "phi_pretrained.pt"), gate=os.path.join(c, "gate.pt"), meta=os.path.join(c, "meta_state.pt"))


def _need(path, what):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{what} checkpoint missing: {path} (run the earlier stage, or point --run-dir at a finished run)")
    return path


def load_components(cfg, paths, device, ledger=None, need_phi=False, need_gate=False, make_engine=True, use_meta_proxy=None, phi_source="meta"):
    """use_meta_proxy: None = use proxy_meta.pt iff meta.proxy_update is on and this run has meta-trained (meta_state.pt + proxy_meta.pt exist); True/False force it.
    phi_source: 'meta' = the meta-trained Phi (phi.pt); 'pretrained' = the demo-progress-pretrained Phi only (ablation)."""
    cp, p = ckpt_paths(paths), cfg.policy
    base, norm = F.load_base(_need(cp["base"], "base policy"), device, p.base_hidden, p.base_depth, p.chunk_h)
    if use_meta_proxy is None:
        use_meta_proxy = cfg.meta.proxy_update and os.path.exists(cp["proxy_meta"]) and os.path.exists(cp["meta"])      # only for runs that have meta-trained
    proxy, bank = PX.load_proxy(_need(cp["proxy_meta"] if use_meta_proxy else cp["proxy"], "proxy bank"), device, p.chunk_h)
    if proxy.dz != p.ctx_dim:
        raise ValueError(f"proxy context dim {proxy.dz} != policy.ctx_dim {p.ctx_dim}")
    comp = Components(cfg=cfg, device=device, base=base, norm=norm, proxy=proxy, bank=bank)
    if need_phi:
        comp.phi = PH.load_phi(_need(cp["phi"] if phi_source == "meta" else cp["phi_pre"], f"Phi ({phi_source})"), device)
    if need_gate:
        comp.gate = GT.load_gate(_need(cp["gate"], "gate"), device, require_trained=True)
    if make_engine:
        attach_engine(comp, ledger)
    return comp


def attach_engine(comp, ledger=None):
    e, p = comp.cfg.env, comp.cfg.policy
    comp.vec = V.VecMetaWorld(e.n_workers, e.n_slots, e.mp_start)
    comp.engine = RO.RolloutEngine(comp.vec, comp.base, comp.proxy, comp.norm, comp.device, horizon=e.horizon, chunk_h=p.chunk_h,
                                   exec_len=p.exec_len, euler_steps=p.euler_steps, ledger=ledger)
    return comp
