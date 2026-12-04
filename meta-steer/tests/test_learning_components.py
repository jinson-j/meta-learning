import numpy as np, pytest, torch
from metasteer.envs.rollout import Episode, Job
from metasteer.learn import inner as IN
from metasteer.models import gate as GT, proposer as PH


# ------------------------------------------------------------------ inner loop (evolution strategies over contexts)
class QuadEngine:
    """Return = -||z - z*||^2 (+noise); success never. Known optimum -> the ES direction is checkable."""
    def __init__(self, zstar, noise=0.0, seed=0): self.zs, self.n, self.rng, self.jobs = np.asarray(zstar, np.float32), noise, np.random.default_rng(seed), []
    def run(self, jobs, cat="x"):
        self.jobs += list(jobs)
        return [Episode(j, 0.0, -1, float(-((j.z - self.zs) ** 2).sum() + self.n * self.rng.standard_normal()), np.zeros((3, 39), np.float32), np.zeros((2, 4), np.float32), np.zeros(2, np.float32)) for j in jobs]


def test_centered_ranks_semantics():
    r = IN.centered_ranks([0, 0, 0, 1], [1, 2, 3, 0], 0.01)                                            # success dominates return
    assert np.allclose(r, [-0.5, -1 / 6, 1 / 6, 0.5])
    assert np.all(IN.centered_ranks([0, 0, 0], [1.0, 1.001, 0.999], 0.01) == 0)                        # within tolerance -> ties -> zero advantage
    assert abs(IN.centered_ranks([0, 1, 0, 1, 0], [3, 1, 4, 1, 5], 1e-6).sum()) < 1e-12              # centered
    assert IN.centered_ranks([1.0], [0.0], 0.01).tolist() == [0.0]


def test_es_moves_toward_the_optimum_and_shuffled_control_does_not():
    zs, dz = np.ones(8, np.float32), 8
    kw = dict(dz=dz, sigma=0.5, lr=0.1, G=8, M=2, rounds=60, seed=3, key_mode="true", tol=1e-6)
    good = IN.adapt_context(QuadEngine(zs), "f", [0], **kw)
    shuf = IN.adapt_context(QuadEngine(zs), "f", [0], shuffle=True, **kw)
    d0 = float(np.linalg.norm(zs))
    assert np.linalg.norm(good.mu.numpy() - zs) < 0.2 * d0 and np.linalg.norm(shuf.mu.numpy() - zs) > 0.9 * d0
    assert good.n_episodes == 60 * 2 * 8 and good.stats[-1]["round"] == 60


def test_group_structure_antithetic_pairs_and_budget():
    eng = QuadEngine(np.zeros(4)); mu0 = torch.full((4,), 0.3)
    IN.adapt_context(eng, "f", [0, 1, 2], dz=4, sigma=0.5, lr=0.1, G=6, M=2, rounds=2, mu0=mu0, seed=1, key_mode="true")
    zs = np.stack([j.z for j in eng.jobs]).reshape(2 * 2, 6, 4)                                       # (rounds*M groups, G, dz)
    r1 = zs[0] - 0.3                                                                                  # first round, first group: mu = mu0 exactly (no update yet)
    assert np.allclose(r1[:3], -r1[3:], atol=1e-6)                                                     # antithetic pairs: second half mirrors the first
    assert len({j.seed for j in eng.jobs}) == len(eng.jobs)                                           # every episode has its own seed
    assert all(j.family == "f" and j.task in (0, 1, 2) for j in eng.jobs)


def test_all_tied_group_gives_zero_update_and_no_nan():
    class Tie(QuadEngine):
        def run(self, jobs, cat="x"): return [Episode(j, 0.0, -1, 5.0, np.zeros((3, 39), np.float32), np.zeros((2, 4), np.float32), np.zeros(2, np.float32)) for j in jobs]
    r = IN.adapt_context(Tie(np.zeros(4)), "f", [0], dz=4, sigma=0.5, lr=0.1, G=4, M=2, rounds=3, key_mode="true")
    assert all(s["grad_norm"] == 0.0 and s["tie_frac"] == 1.0 for s in r.stats) and torch.isfinite(r.mu).all() and float(r.mu.norm()) == 0.0


def test_success_dominates_return_in_the_key():
    class S(QuadEngine):                                                  # only contexts with z[0] > 0 succeed, yet their DENSE return is the worst
        def run(self, jobs, cat="x"): return [Episode(j, float(j.z[0] > 0), -1, float(-100 * (j.z[0] > 0)), np.zeros((3, 39), np.float32), np.zeros((2, 4), np.float32), np.zeros(2, np.float32)) for j in jobs]
    r = IN.adapt_context(S(np.zeros(4)), "f", [0], dz=4, sigma=0.5, lr=0.1, G=8, M=2, rounds=25, seed=0, key_mode="true")
    assert float(r.mu[0]) > 0.3                                           # climbs toward success despite the lower dense return


def test_on_round_hook_and_determinism():
    seen = []
    a = IN.adapt_context(QuadEngine(np.ones(4)), "f", [0], dz=4, sigma=0.5, lr=0.1, G=4, M=1, rounds=3, seed=5, key_mode="true", on_round=lambda r, mu: seen.append((r, float(mu.norm()))))
    b = IN.adapt_context(QuadEngine(np.ones(4)), "f", [0], dz=4, sigma=0.5, lr=0.1, G=4, M=1, rounds=3, seed=5, key_mode="true")
    assert [r for r, _ in seen] == [0, 1, 2, 3] and seen[0][1] == 0.0 and torch.equal(a.mu, b.mu)


def test_key_modes():
    ep = [Episode(Job("f", 0, 0), 0.0, -1, 7.0, np.stack([np.zeros(39, np.float32), np.ones(39, np.float32) * 0.1]), np.zeros((1, 4), np.float32), np.zeros(1, np.float32))]
    assert IN.episode_returns_for_key(ep, "true", None, 0, "cpu")[0] == 7.0 and IN.episode_returns_for_key(ep, "success_only", None, 0, "cpu")[0] == 0.0
    with pytest.raises(ValueError): IN.episode_returns_for_key(ep, "phi", None, 0, "cpu")
    with pytest.raises(ValueError): IN.episode_returns_for_key(ep, "bogus", None, 0, "cpu")


# ------------------------------------------------------------------ Phi
def _ep(o0, oT, act, succ=0.0, dense=0.0):
    return Episode(Job("f", 0, 0), succ, -1, dense, np.stack([o0, oT]).astype(np.float32), np.asarray(act, np.float32), np.zeros(len(act), np.float32))


def test_features_finite_with_grads_and_slot_layout():
    obs = torch.zeros(3, 39, requires_grad=True)
    PH.PhiNet()(obs).sum().backward()
    assert torch.isfinite(obs.grad).all() and PH.entity_features(obs).shape == (3, PH.N_FEATS)
    o = torch.zeros(1, 39); o[0, 0:3] = torch.tensor([0.1, 0.2, 0.3]); o[0, 4:7] = torch.tensor([0.4, 0.5, 0.6]); o[0, 36:39] = torch.tensor([1.0, 1.0, 1.0])
    f = PH.entity_features(o)[0]
    assert torch.allclose(f[0:3], PH._REL * (o[0, 4:7] - o[0, 0:3]))                                   # rel[0] = obj1 - hand
    assert f[-1] == 0.0                                                                                # no second object
    o[0, 11:14] = torch.tensor([0.0, 0.0, 0.5]); assert PH.entity_features(o)[0, -1] == 1.0


def test_potential_return_telescopes_and_smoothness():
    phi = PH.PhiNet().eval(); O = torch.randn(12, 39)
    with torch.no_grad(): P = phi(O)
    assert torch.allclose((P[1:] - P[:-1]).sum(), P[-1] - P[0], atol=1e-5)                              # shaped reward r~ = Phi(s')-Phi(s) sums to Phi(s_T)-Phi(s_0)
    assert PH.smoothness(np.zeros((1, 4))) == 0.0 and PH.smoothness(np.ones((5, 4))) == 0.0
    assert np.isclose(PH.smoothness(np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], np.float32)), 0.5)       # mean of [1, 0]
    e = _ep(O[0].numpy(), O[-1].numpy(), np.zeros((3, 4)))
    r = PH.episode_returns(phi, [e], 0.5, "cpu")[0]
    assert np.isclose(r, float(P[-1] - P[0]), atol=1e-5)
    e2 = _ep(O[0].numpy(), O[-1].numpy(), [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]])
    assert PH.episode_returns(phi, [e2], 0.5, "cpu")[0] < r                                              # jerkier episode is penalised (fixed term)
    assert PH.episode_returns(phi, [], 0.5, "cpu").shape == (0,)


def test_ranking_loss_pair_definition():
    D = torch.tensor([[0.0, 1.0, 2.0]])
    l, acc, n = PH.ranking_loss(D, torch.zeros(1, 3), torch.tensor([[0.0, 10.0, 20.0]]), 1.0, 0.5); assert n == 3 and float(acc) == 1.0
    l, acc, n = PH.ranking_loss(D, torch.zeros(1, 3), torch.tensor([[0.0, 0.2, 0.4]]), 1.0, 0.5); assert n == 0                           # within the margin -> not a pair
    l, acc, n = PH.ranking_loss(D, torch.tensor([[1.0, 0, 0]]), torch.tensor([[0.0, 99, 99]]), 1.0, 0.5); assert n == 2 and float(acc) == 0.0   # success beats dense; D disagrees
    l, acc, n = PH.ranking_loss(torch.tensor([[1.0, 1.0]]), torch.zeros(1, 2), torch.tensor([[0.0, 9.0]]), 1.0, 0.5); assert n == 1 and float(acc) == 0.0   # D tie counts as wrong


def test_group_buffer_ring_and_size_assertion():
    buf = PH.GroupBuffer(3, 2)
    eps = lambda v: [_ep(np.full(39, v), np.full(39, v + 1), np.zeros((2, 4)), 0.0, float(v)) for _ in range(2)]
    for v in range(5): buf.add(eps(v))
    assert len(buf) == 3 and sorted(buf.o0[:, 0, 0].tolist()) == [2.0, 3.0, 4.0]                      # oldest two overwritten
    with pytest.raises(AssertionError): buf.add(eps(0)[:1])
    b2 = PH.GroupBuffer(3, 2); b2.load(buf.state()); assert len(b2) == 3 and np.array_equal(b2.dense, buf.dense)


def _synth_groups(n, G, rng):
    """true return = -(distance of obj1 to goal); Phi can read it from the entity features."""
    gs = []
    for _ in range(n):
        o0 = rng.standard_normal(39).astype(np.float32) * 0.2; grp = []
        for _ in range(G):
            oT = o0.copy(); oT[4:7] += rng.standard_normal(3) * 0.3; d = float(np.linalg.norm(oT[4:7] - oT[36:39]))
            grp.append(_ep(o0, oT, np.zeros((2, 4)), 0.0, 100.0 * (1.0 - d)))
        gs.append(grp)
    return gs


def test_phi_ranking_update_learns_and_generalises():
    rng = np.random.default_rng(0); torch.manual_seed(0)
    buf = PH.GroupBuffer(512, 8)
    for g in _synth_groups(400, 8, rng): buf.add(g)
    phi = PH.PhiNet(); opt = torch.optim.Adam(phi.parameters(), 1e-3)
    before = PH.rank_acc_on_groups(phi, _synth_groups(60, 8, rng), 0.0, 0.5, "cpu")
    info = PH.phi_update(phi, opt, buf, rng, "cpu", 300, 64, 0.0, 1.0, 0.5)
    after = PH.rank_acc_on_groups(phi, _synth_groups(60, 8, rng), 0.0, 0.5, "cpu")                      # fresh groups never trained on
    assert info["acc"] > 0.8 and after > 0.85 and after > before + 0.2
    assert PH.phi_update(phi, opt, PH.GroupBuffer(4, 8), rng, "cpu", 3, 4, 0.0, 1.0, 0.5) is None


def test_demo_progress_pairs_invariants():
    rng = np.random.default_rng(0)
    ep = np.repeat(np.arange(6), 30); step = np.tile(np.arange(30), 6); succ = np.repeat(np.arange(6) * 30 + 19, 30)       # success at step 19 of each 30-step episode
    use = ep != 5
    i, j = PH.demo_progress_pairs(dict(ep=ep, succ_step=succ, use=use), rng, 5000, 5)
    assert np.all(ep[i] == ep[j]) and np.all(j - i >= 5) and np.all(j <= succ[i]) and np.all(use[i]) and np.all(step[i] <= 14)
    with pytest.raises(ValueError): PH.demo_progress_pairs(dict(ep=ep, succ_step=succ, use=use), rng, 10, 25)               # no eligible pair


# ------------------------------------------------------------------ gate
def test_listwise_loss_prefers_best_candidate_and_ignores_padding():
    lg = torch.tensor([[0.0, 3.0, 0.0, 0.0]]); ci = torch.tensor([[0, 1, 2]]); cv = torch.tensor([[True, True, True]]); sc = torch.tensor([[0.0, 1.0, 0.0]])
    good, t1 = GT.listwise_loss(lg, ci, cv, sc, 0.1); bad, t2 = GT.listwise_loss(-lg, ci, cv, sc, 0.1)
    assert float(good) < float(bad) and float(t1) == 1.0 and float(t2) == 0.0
    ci2, cv2, sc2 = torch.tensor([[0, 1, 2, 3]]), torch.tensor([[True, True, True, False]]), torch.tensor([[0.0, 1.0, 0.0, 99.0]])        # padded slot with a huge score must be ignored
    a, _ = GT.listwise_loss(lg, ci2, cv2, sc2, 0.1)
    assert torch.isclose(a, good, atol=1e-6)


def test_gate_masking_modes_and_buffer():
    torch.manual_seed(0); g = GT.Gate(4, 16); vec = torch.randn(5, 3); vec[0] = 0; f = np.random.randn(GT.PROBE_DIM).astype(np.float32)
    hidden = np.array([False, False, True, False, True])
    mu, w = g.warm_start(f, vec, hidden, "mixture")
    assert w[2] == 0 and w[4] == 0 and np.isclose(float(w.sum()), 1.0) and torch.allclose(mu, (w[:, None] * vec).sum(0))
    mu1, w1 = g.warm_start(f, vec, hidden, "argmax"); assert float(w1.max()) == 1.0 and w1[2] == 0 and w1[4] == 0 and torch.allclose(mu1, vec[int(w1.argmax())])
    buf = GT.GateBuffer(2, 5, 3)
    for k in range(3): buf.add(np.full(GT.PROBE_DIM, k, np.float32), [0, 1][:1 + (k % 2)], [0.5, 0.1][:1 + (k % 2)])
    assert len(buf) == 2 and buf.cv.sum(1).tolist() == [1, 2]                                         # slot 0 was overwritten by the third sample (1 candidate)
    with pytest.raises(AssertionError): buf.add(np.zeros(GT.PROBE_DIM, np.float32), [0, 1, 2, 3], [0] * 4)


def test_gate_learns_a_family_to_context_map():
    rng = np.random.default_rng(0); torch.manual_seed(0); K = 5
    gate = GT.Gate(K, 32); opt = torch.optim.Adam(gate.parameters(), 3e-3); buf = GT.GateBuffer(256, K + 1, 4)
    feats = rng.standard_normal((6, GT.PROBE_DIM)).astype(np.float32); best = [1, 2, 3, 4, 5, 1]                # 6 "families"; the best context of family k is best[k]
    for _ in range(200):
        k = int(rng.integers(6)); cands = [0, best[k]] + [int(c) for c in rng.choice([c for c in range(1, K + 1) if c != best[k]], 2, replace=False)]
        buf.add(feats[k], cands, [0.0 if c != best[k] else 1.0 for c in cands])
    info = GT.gate_update(gate, opt, buf, rng, "cpu", 300, 64, 0.1)
    assert info["top1"] > 0.9
    top = [int(gate.warm_start(feats[k], torch.eye(K + 1), None, "argmax")[1].argmax()) for k in range(6)]
    assert top == best


def test_probe_features_shape_and_content():
    O = np.zeros((10, 39), np.float32); O[:, 4:7] = (0.0, 0.5, 0.0); O[5:, 4:7] += 0.1; O[:, 0:3] = (0.0, 0.5, 0.2); O[:, 3] = 0.7
    e = Episode(Job("f", 0, 0), 1.0, 3, 0.0, O, np.zeros((9, 4), np.float32), np.zeros(9, np.float32))
    f = GT.probe_features([e, e])
    assert f.shape == (GT.PROBE_DIM,) and np.isfinite(f).all() and np.isclose(f[39 + 3], 1.0) and np.isclose(f[39 + 4], 0.7) and np.isclose(f[39 + 5], 1.0)


def test_untrained_gate_checkpoint_is_refused_for_evaluation(tmp_path):
    g = GT.Gate(5, 16)
    p = str(tmp_path / "g.pt")
    GT.save_gate(p, g, 16, extra=dict(meta_iters=0, trained=False))
    GT.load_gate(p)                                                   # loading for inspection / resuming is fine
    with pytest.raises(ValueError, match="never trained"):
        GT.load_gate(p, require_trained=True)                         # evaluation must not silently use a random warm start
    GT.save_gate(p, g, 16, extra=dict(meta_iters=3, trained=True))
    assert GT.load_gate(p, require_trained=True).n_out == 6


def test_gate_needs_a_probe_when_enabled():
    from metasteer.config import Config
    with pytest.raises(AssertionError): Config.from_dict({"gate": {"enabled": True, "n_probe": 0}})
    Config.from_dict({"gate": {"enabled": False, "n_probe": 0}})
