import os, pytest, yaml
from metasteer.config import Config
from metasteer.data import heldout, splits as SP


def test_unknown_keys_raise():
    with pytest.raises(ValueError): Config.from_dict({"inner": {"Gg": 3}})
    with pytest.raises(ValueError): Config.from_dict({"nonsense": {}})


def test_yaml_scientific_notation_and_int_float_coercion():
    c = Config.from_dict(yaml.safe_load("base: {lr: 1e-3}\ninner: {sigma_mult: 1}\nmeta: {n_inner: 5.0}"))
    assert c.base.lr == 1e-3 and isinstance(c.base.lr, float) and c.inner.sigma_mult == 1.0 and c.meta.n_inner == 5 and isinstance(c.meta.n_inner, int)


def test_validation():
    with pytest.raises(AssertionError): Config.from_dict({"inner": {"G": 7}})
    with pytest.raises(AssertionError): Config.from_dict({"meta": {"eval_rounds": 2, "eval_checkpoints": [0, 4]}})
    with pytest.raises(AssertionError): Config.from_dict({"policy": {"chunk_h": 4, "exec_len": 8}})


def test_material_hash_ignores_hardware_but_not_science():
    a = Config.from_dict({}); b = Config.from_dict({"runtime": {"device": "cpu"}, "env": {"n_workers": 7}, "paths": {"run_dir": "x"}})
    assert a.material_hash() == b.material_hash()
    assert a.material_hash() != Config.from_dict({"inner": {"G": 16}}).material_hash()
    assert a.material_hash() != Config.from_dict({"eval": {"phi_source": "pretrained"}}).material_hash()


def test_splits_properties():
    from metaworld.env_dict import ML45_V3
    sp = SP.make_splits(); allf = sp["B"] + sp["U"] + sp["Q"]
    assert sorted(allf) == sorted(ML45_V3["train"].keys()) and len(allf) == len(set(allf)) == 45
    assert (len(sp["Q"]), len(sp["U"]), len(sp["B"])) == (9, 10, 26)
    for a in "BUQ":                                       # stems never straddle buckets
        for b in "BUQ":
            if a < b: assert not ({SP.stem(f) for f in sp[a]} & {SP.stem(f) for f in sp[b]})
    assert set(SP.HELDOUT_NAMES) == set(ML45_V3["test"].keys()) and not (set(SP.HELDOUT_NAMES) & set(allf))
    assert SP.meta_pool(sp) == sorted(sp["B"] + sp["U"])


def test_override_validation():
    c = Config.from_dict({"splits": {"override_B": ["reach-v3"], "override_U": ["push-v3"], "override_Q": ["sweep-v3"]}})
    assert SP.get_splits(c) == {"B": ["reach-v3"], "U": ["push-v3"], "Q": ["sweep-v3"]}
    with pytest.raises(AssertionError): SP.get_splits(Config.from_dict({"splits": {"override_B": ["reach-v3"], "override_U": ["reach-v3"]}}))
    with pytest.raises(AssertionError): SP.get_splits(Config.from_dict({"splits": {"override_B": ["door-lock-v3"]}}))      # held-out family
    with pytest.raises(AssertionError): SP.get_splits(Config.from_dict({"splits": {"override_U": ["push-v3"]}}))           # B empty
    with pytest.raises(AssertionError): SP.get_splits(Config.from_dict({"splits": {"override_B": ["not-a-family"]}}))


def test_heldout_guard_flow(tmp_path):
    log = str(tmp_path / "exp_log.md")
    with pytest.raises(heldout.HeldoutError): heldout.authorize(log, "HL-001", "abc")                 # nothing declared
    with pytest.raises(heldout.HeldoutError): heldout.declare(log, "abc", "", "m", "r")                # empty field
    did = heldout.declare(log, "abc", "purpose", "measure", "rule"); assert did == "HL-001"
    with pytest.raises(heldout.HeldoutError): heldout.authorize(log, did, "WRONG")                     # config changed after declaring
    tok = heldout.authorize(log, did, "abc"); assert tok.valid and heldout.require(tok) is tok
    with pytest.raises(heldout.HeldoutError): heldout.authorize(log, did, "abc")                       # single use
    assert heldout.declare(log, "abc", "p", "m", "r") == "HL-002"
    assert "HL-001 status: CONSUMED" in open(log).read()
    with pytest.raises(heldout.HeldoutError): heldout.HeldoutToken("x", "y", object())                 # cannot be forged directly
    with pytest.raises(heldout.HeldoutError): heldout.require(None)


def test_heldout_unreachable_without_token(tmp_path):
    from metasteer.envs import meta_world, rollout
    with pytest.raises(heldout.HeldoutError): meta_world.load_tasks("test", str(tmp_path))
    from fakes import FakeVec, tiny_nets
    base, proxy, bank, nrm = tiny_nets()
    eng = rollout.RolloutEngine(FakeVec(), base, proxy, nrm, "cpu")
    for fam, split in (("door-lock-v3", "test"), ("door-lock-v3", "train"), ("reach-v3", "test")):
        with pytest.raises(heldout.HeldoutError): eng.run([rollout.Job(fam, 3, 0, split=split)])
    assert len(eng.run([rollout.Job("reach-v3", 3, 0)])) == 1                                         # ordinary families run


def test_every_shipped_config_loads_and_validates():
    import glob
    from metasteer.config import Config
    from metasteer.data import splits as SP
    paths = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "configs", "*.yaml")))
    assert len(paths) >= 3
    for p in paths:
        cfg = Config.load(p)                                   # unknown keys / bad values raise
        sp = SP.get_splits(cfg)
        assert not set(sp["B"]) & set(sp["Q"]) and not set(sp["U"]) & set(sp["Q"]) and not set(sp["B"]) & set(sp["U"])
        assert not set(SP.HELDOUT_NAMES) & set(sp["B"] + sp["U"] + sp["Q"])
        assert cfg.material_hash() == Config.from_dict(cfg.to_dict()).material_hash()
