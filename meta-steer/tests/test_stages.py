import json, os, numpy as np, pytest, torch
from metasteer.config import Config
from metasteer.components import ckpt_paths
from metasteer.data import demos as DM
from metasteer.learn import stages
from metasteer.models import flow as F, proposer as PH, proxy as PX
from metasteer.runtime import JsonlLogger, run_paths

pytestmark = pytest.mark.sim
FAMS = ["reach-v3", "push-v3"]


@pytest.fixture(scope="module")
def stage_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("stages")
    cfg = Config.from_dict(dict(paths=dict(run_dir=str(d), cache_dir=os.path.join(os.path.dirname(os.path.dirname(__file__)), "cache")), runtime=dict(device="cpu"), env=dict(n_workers=0),
                                policy=dict(base_hidden=64, base_depth=2, proxy_hidden=64, proxy_depth=2), demos=dict(n_per_family=6, attempt_cap=30, val_eps_per_family=1),
                                base=dict(steps=600, batch=256, ckpt_every=200, lr=2e-3), proxy=dict(steps=600, batch=256, log_every=300, lr=2e-3), phi=dict(pretrain_steps=300)))
    paths = run_paths(str(d)); cp = ckpt_paths(paths); log = JsonlLogger(os.path.join(paths["logs"], "s.jsonl"))
    r = dict(cfg=cfg, paths=paths, cp=cp, log=log, logfile=os.path.join(paths["logs"], "s.jsonl"))
    r["demos"] = stages.collect_demos(cfg, FAMS, paths, log)
    r["base"] = stages.train_base(cfg, FAMS, paths, torch.device("cpu"), cp, log)
    r["proxy"] = stages.train_proxy(cfg, FAMS, paths, torch.device("cpu"), cp, log)
    r["phi"] = stages.pretrain_phi(cfg, FAMS, paths, torch.device("cpu"), cp, log)
    return r


def test_demo_files_follow_the_documented_format(stage_run):
    cfg, paths = stage_run["cfg"], stage_run["paths"]
    for f in FAMS:
        d = np.load(DM.demo_path(paths["demos"], f))
        assert set(d.files) >= {"obs", "act", "ep", "t", "tried", "kept", "tail"} and int(d["kept"]) == 6 and int(d["tail"]) == cfg.demos.tail
        assert d["obs"].shape[1] == 39 and d["act"].shape[1] == 4 and np.abs(d["act"]).max() <= 1.0 and len(d["obs"]) == len(d["act"]) == len(d["ep"])
    D = DM.load_demos(paths["demos"], FAMS, 1)
    assert D["families"] == FAMS and set(D["fam"].tolist()) == {0, 1} and D["isval"].sum() > 0 and not D["isval"].all()
    first = D["succ_step"][D["ep"] == 0][0]; L = int((D["ep"] == 0).sum())
    assert 0 <= first < L and L - 1 - (first - np.nonzero(D["ep"] == 0)[0][0]) == cfg.demos.tail                 # each episode ends `tail` steps after its first success
    assert stage_run["demos"][0].get("skipped") is None
    again = stages.collect_demos(cfg, FAMS, paths, None); assert all(r.get("skipped") for r in again)             # collection is idempotent (existing files are kept)


def test_base_training_reduces_the_flow_matching_loss_and_saves_a_loadable_policy(stage_run):
    L = [json.loads(l) for l in open(stage_run["logfile"])]; b = [r for r in L if r.get("stage") == "base"]
    assert b[-1]["step"] == 600 and b[-1]["val"] is not None and [r["step"] for r in b] == [200, 400, 600]
    net, nrm = F.load_base(stage_run["cp"]["base"], "cpu", 64, 2, 8)
    assert not any(p.requires_grad for p in net.parameters()) and nrm.mu.shape == (39,)
    D = DM.load_demos(stage_run["paths"]["demos"], FAMS, 1); on = torch.from_numpy(nrm(D["obs"])); ch = torch.from_numpy(F.make_chunks(D["act"], D["ep"], 8))
    torch.manual_seed(0); fresh = F.FlowNet(64, 2, 8)
    with torch.no_grad():
        mean_loss = lambda m: float(np.mean([float(F.fm_loss(m, on, ch)) for _ in range(30)]))
        trained, untrained = mean_loss(net), mean_loss(fresh)
    assert trained < 0.8 * untrained, (trained, untrained)                                                          # the saved policy really fits the demos better than an untrained net
    r2 = stages.train_base(stage_run["cfg"], FAMS, stage_run["paths"], torch.device("cpu"), stage_run["cp"], None)    # resume from the finished checkpoint: nothing left to do
    assert r2["steps"] == 600


def test_proxy_uses_its_context_and_null_context_is_learned(stage_run):
    L = [json.loads(l) for l in open(stage_run["logfile"])]; p = [r for r in L if r.get("stage") == "proxy"][-1]
    assert p["loss_own_ctx"] < p["loss_null_ctx"]                                                                # the context carries task information
    net, bank = PX.load_proxy(stage_run["cp"]["proxy"], "cpu", 8)
    assert bank.names == FAMS and bank.E.shape == (2, 16) and np.isclose(bank.rms, float(bank.E.pow(2).mean().sqrt()))
    assert float((bank.E[0] - bank.E[1]).norm()) > 0.1                                                           # families got distinct contexts


def test_phi_pretraining_ranks_held_out_demo_pairs(stage_run):
    assert stage_run["phi"]["val_pair_acc"] > 0.7
    phi = PH.load_phi(stage_run["cp"]["phi_pre"], "cpu"); assert isinstance(phi, PH.PhiNet)


def test_import_legacy_reads_testbed_checkpoints(tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not (os.path.exists(os.path.join(root, "cache", "base.pt")) and os.path.exists(os.path.join(root, "cache", "latent.pt"))):
        pytest.skip("testbed checkpoints not present")
    cp = ckpt_paths(run_paths(str(tmp_path))); stages.import_legacy(root, cp)
    net, nrm = F.load_base(cp["base"], "cpu"); prox, bank = PX.load_proxy(cp["proxy"], "cpu")
    assert len(bank.names) == 26 and bank.dz == 16 and prox.dz == 16 and net.h == 8
    with pytest.raises(FileNotFoundError): stages.import_legacy(str(tmp_path), cp)
