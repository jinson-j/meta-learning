import os, numpy as np, pytest, torch
from metasteer.config import Config
from metasteer.data import splits as SP
from metasteer.eval import protocol as PR
from metasteer.learn import meta as MT
from metasteer.models import gate as GT, proposer as PH
from metasteer.runtime import JsonlLogger, Ledger, run_paths
from fakes import FAMS, make_comp

NAMES = ["reach-v3", "push-v3", "door-open-v3"]            # context bank (B)


def cfg_for(tmp, **over):
    d = dict(paths=dict(run_dir=str(tmp)), runtime=dict(device="cpu"), env=dict(n_eval_instances=4, n_workers=0),
             policy=dict(chunk_h=8, exec_len=4, ctx_dim=4), phi=dict(hidden=32, depth=2, buffer_groups=256, lr=3e-3), gate=dict(hidden=32, n_probe=1, n_cand=3, n_gate_eval=2, buffer_size=128, lr=3e-3),
             inner=dict(G=4, M=1, rounds=3, sigma_mult=0.5, lr_mult=0.3),
             meta=dict(iterations=4, n_inner=4, fams_per_iter=3, phi_steps=20, gate_steps=20, eval_every=2, n_test_rest=1, n_test_reserve=1, eval_rounds=2, eval_checkpoints=[0, 2]),
             eval=dict(rounds=2, checkpoints=[0, 2]))
    for k, v in over.items(): d.setdefault(k, {}).update(v)
    return Config.from_dict(d)


SPLITS = {"B": NAMES, "U": ["drawer-close-v3", "window-open-v3"], "Q": ["button-press-v3", "sweep-v3"]}
TASKS = {f: list(range(50)) for f in FAMS}


def trainer(tmp, **over):
    cfg = cfg_for(tmp, **over); led = Ledger()
    comp, partner = make_comp(cfg, NAMES, 4, ledger=led)
    paths = run_paths(str(tmp))
    return MT.MetaTrainer(comp, SPLITS, TASKS, paths, JsonlLogger(os.path.join(paths["logs"], "meta.jsonl")), led), comp, led, cfg


def test_hidden_mask():
    names = ["door-open-v3", "door-close-v3", "reach-v3"]
    m = PR.hidden_mask_for("door-open-v3", names, "meta", True); assert m.tolist() == [False, True, True, False]        # own + same stem hidden, null never
    m = PR.hidden_mask_for("door-open-v3", names, "meta", False); assert m.tolist() == [False, True, False, False]       # own only
    assert PR.hidden_mask_for("door-lock-v3", names, "meta", True).tolist() == [False, True, True, False]               # an uncovered family still hides same-stem siblings in the meta protocol
    assert not PR.hidden_mask_for("door-open-v3", names, "none").any()                                                  # real held-out protocol: nothing hidden
    with pytest.raises(ValueError): PR.hidden_mask_for("x", names, "bogus")


def test_adapt_and_evaluate_budget_accounting_and_improvement(tmp_path):
    tr, comp, led, cfg = trainer(tmp_path)
    comp.gate = None                                                                                                   # no gate: budget = rounds*M*G only
    r = PR.adapt_and_evaluate(comp, "push-v3", TASKS["push-v3"], rounds=6, checkpoints={0, 3, 6}, key_mode="true", seed=1, collect=True)
    ic = cfg.inner
    assert r["episodes"] == {0: 0, 3: 3 * ic.M * ic.G, 6: 6 * ic.M * ic.G} and r["n_probe"] == 0 and r["n_eval"] == 4 and len(r["groups"]) == 6 * ic.M
    assert led.snapshot()["adapt"] == 6 * ic.M * ic.G and led.snapshot()["eval"] == 4 * (1 + 3)                           # base eval + 3 checkpoint evals, 4 instances each
    comp.gate = GT.Gate(len(NAMES), 32).eval()
    r2 = PR.adapt_and_evaluate(comp, "push-v3", TASKS["push-v3"], rounds=2, checkpoints={0, 2}, key_mode="success_only", seed=1)
    assert r2["n_probe"] == 1 and r2["episodes"] == {0: 1, 2: 1 + 2 * ic.M * ic.G}                                      # gate probes are counted in the budget
    assert set(r2["gate_weights_top"]) <= {"<null>"} | set(NAMES) and "push-v3" not in r2["gate_weights_top"]           # own context is hidden from the gate


def test_meta_iteration_bookkeeping(tmp_path):
    tr, comp, led, cfg = trainer(tmp_path)
    rec, tests = tr.iterate(0)
    assert set(rec["S"]) <= set(SP.meta_pool(SPLITS)) and len(rec["S"]) == 4 and rec["n_rest"] == len(SP.meta_pool(SPLITS)) - 4        # rest = pool \ S
    assert len(rec["processed"]) == 3 and set(rec["processed"]) <= set(rec["S"]) and rec["key_mode"] == "true"               # warm-up iteration uses the TRUE return
    assert not (set(rec["S"]) & set(SPLITS["Q"])) and not (set(rec["S"]) & set(SP.HELDOUT_NAMES))                        # reserve and held-out never in S
    ic, mc = cfg.inner, cfg.meta; c = led.snapshot()
    assert c["adapt"] == 3 * ic.rounds * ic.M * ic.G and c["post"] == 3 * mc.n_post_groups * ic.G and c["probe"] == 3 * cfg.gate.n_probe
    assert len(tr.phi_buf) == 3 * (ic.rounds * ic.M + mc.n_post_groups) and len(tr.gate_buf) == 3 and tr.gate_trained
    assert rec["phi_update"]["steps"] > 0 and rec["gate_update"]["steps"] == 20 and tests == []                          # eval_every=2 -> no test phase after iteration 0
    rec1, tests1 = tr.iterate(1)
    assert rec1["key_mode"] == "phi" and {t["group"] for t in tests1} == {"remainder", "reserve"}
    for t in tests1:
        assert set(t["curve"]) == {0, 2} and t["split"] == "train" and t["episodes"][2] == 1 + 2 * ic.M * ic.G and t["phi_acc_true"] is None or 0 <= t["phi_acc_true"] <= 1
        assert (t["family"] in set(SP.meta_pool(SPLITS)) - set(rec1["S"])) if t["group"] == "remainder" else t["family"] in SPLITS["Q"]
    assert "reserve" in {t["group"] for t in tests1} and tr.it_done == 2


def test_gate_candidates_never_include_hidden_contexts(tmp_path):
    tr, comp, led, cfg = trainer(tmp_path, gate=dict(n_cand=4))
    mask = PR.hidden_mask_for("reach-v3", NAMES, "meta", True)                          # hides reach (own) only; stems differ
    feats = np.zeros(GT.PROBE_DIM, np.float32)
    rng = np.random.default_rng(0)
    for _ in range(20): tr._gate_sample("reach-v3", list(range(30)), feats, mask, rng)
    ci, cv = tr.gate_buf.ci[:len(tr.gate_buf)], tr.gate_buf.cv[:len(tr.gate_buf)]
    used = set(ci[cv].tolist()); assert 0 in used and (1 not in used) and used <= {0, 2, 3}                              # row 1 = reach-v3's own context: never offered as a candidate
    assert all(ci[i][cv[i]][0] == 0 for i in range(len(ci)))                                                            # null context is always candidate #0


def test_meta_training_learns_phi_and_gate_on_a_synthetic_problem(tmp_path):
    """The synthetic engine has a known structure (see fakes.SynthEngine): the best context of family f is a PARTNER family's context, and obj1's final distance
    to goal tracks quality. After meta-training, Phi must rank held-out groups well and the gate's warm start must beat the null warm start."""
    tr, comp, led, cfg = trainer(tmp_path, meta=dict(iterations=25, eval_every=0, n_inner=6, fams_per_iter=4, phi_steps=40, gate_steps=40), inner=dict(rounds=3, G=6, M=1))
    SP6 = {"B": NAMES, "U": ["drawer-close-v3", "window-open-v3", "button-press-v3"], "Q": ["sweep-v3"]}
    tr.splits, tr.pool = SP6, SP.meta_pool(SP6)
    tr.run()
    rng = np.random.default_rng(5)
    grp = [comp.engine.run([__import__("metasteer.envs.rollout", fromlist=["Job"]).Job(f, 0, int(rng.integers(1 << 30)), z=rng.standard_normal(4).astype(np.float32) * 0.8) for _ in range(6)])
           for f in (list(SP6["U"]) * 8)]
    acc = PH.rank_acc_on_groups(comp.phi, grp, cfg.phi.smooth_lambda, cfg.phi.rank_margin, "cpu")
    assert acc is not None and acc > 0.85, acc
    # gate: measured score of the gate's warm start vs the null warm start, on pool families (own/same-stem contexts hidden)
    from metasteer.envs.rollout import Job
    gain = []
    for f in SP.meta_pool(SP6):
        mask = PR.hidden_mask_for(f, NAMES, "meta", True)
        feats = GT.probe_features(PR.probe(comp.engine, f, list(range(30)), 1, 0))
        mu0, w = comp.gate.warm_start(feats, comp.bank.vectors(), mask, "argmax")
        sc = lambda z: np.mean([e.dense for e in comp.engine.run([Job(f, 0, i, z=z) for i in range(20)])])
        gain.append(sc(mu0.numpy()) - sc(np.zeros(4, np.float32)))
    assert np.mean(gain) > 0                                                                                          # warm start from the gate is better than the null context on average


def test_resume_continues_exactly_where_it_left_off(tmp_path):
    tr, comp, led, cfg = trainer(tmp_path, meta=dict(iterations=2, eval_every=0))
    tr.run(); assert tr.it_done == 2 and os.path.exists(tr.cp["meta"]) and os.path.exists(tr.cp["phi"]) and os.path.exists(tr.cp["gate"])
    n_groups, ledger_before = len(tr.phi_buf), led.snapshot()
    cfg2 = cfg_for(tmp_path, meta=dict(iterations=3, eval_every=0)); led2 = Ledger()
    comp2, _ = make_comp(cfg2, NAMES, 4, ledger=led2); paths = run_paths(str(tmp_path))
    tr2 = MT.MetaTrainer(comp2, SPLITS, TASKS, paths, JsonlLogger(os.path.join(paths["logs"], "meta2.jsonl")), led2)
    assert tr2.it_done == 2 and tr2.gate_trained and len(tr2.phi_buf) == n_groups and led2.snapshot() == ledger_before     # state, buffers and ledger restored
    assert all(torch.equal(a, b) for a, b in zip(tr.comp.phi.parameters(), tr2.comp.phi.parameters()))
    tr2.run(); assert tr2.it_done == 3                                                                                    # runs only iteration 2


def _proxy_run(tmp, anchor_w):
    tr, comp, led, cfg = trainer(tmp, meta=dict(proxy_update=True, proxy_steps=80, proxy_lr=3e-3, proxy_anchor=anchor_w, iterations=1, eval_every=0, proxy_top_frac=0.5))
    g = torch.Generator().manual_seed(9)
    o, x, t, z = torch.randn(64, 39, generator=g), torch.randn(64, 32, generator=g), torch.rand(64, generator=g), torch.randn(64, 4, generator=g)
    z0 = torch.zeros(64, 4); anchor = tr.proxy_anchor
    null0, ctx0 = comp.proxy(o, x, t, z0).detach().clone(), comp.proxy(o, x, t, z).detach().clone()
    assert torch.equal(anchor(o, x, t, z0), null0)                                                       # anchor starts as an exact copy of the pre-update proxy
    tr.run()
    assert os.path.exists(tr.cp["proxy_meta"]) and not any(p.requires_grad for p in anchor.parameters()) and torch.equal(anchor(o, x, t, z0), null0)   # anchor itself never moves
    return float((comp.proxy(o, x, t, z).detach() - ctx0).abs().mean()), float((comp.proxy(o, x, t, z0).detach() - null0).abs().mean())


def test_proxy_outer_update_moves_context_branch_and_the_anchor_restrains_the_null_branch(tmp_path):
    ctx_free, null_free = _proxy_run(tmp_path / "a", 0.0)          # no anchor: the null branch drifts along with the rest of the shared network
    ctx_anch, null_anch = _proxy_run(tmp_path / "b", 100.0)        # strong anchor
    assert ctx_free > 0.01 and ctx_anch > 0.01                      # the update does change the context-conditioned proxy
    assert null_anch < 0.6 * null_free                              # and the anchor term measurably restrains drift of f(.; 0) (the PPS reference branch)


def test_proxy_update_is_off_by_default_and_leaves_weights_untouched(tmp_path):
    tr, comp, led, cfg = trainer(tmp_path, meta=dict(iterations=1, eval_every=0))
    before = [p.detach().clone() for p in comp.proxy.parameters()]; tr.run()
    assert not cfg.meta.proxy_update and all(torch.equal(a, b) for a, b in zip(before, comp.proxy.parameters())) and not os.path.exists(tr.cp["proxy_meta"])
