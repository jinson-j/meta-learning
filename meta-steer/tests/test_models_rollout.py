import numpy as np, pytest, torch
from metasteer.envs import rollout as RO
from metasteer.models import flow as F, proxy as PX
from fakes import FakeVec, tiny_nets


def test_make_chunks_padding_and_episode_boundaries():
    act = np.arange(10, dtype=np.float32)[:, None].repeat(4, 1); ep = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    ch = F.make_chunks(act, ep, 3).reshape(10, 3, 4)[:, :, 0]
    assert ch[0].tolist() == [0, 1, 2] and ch[2].tolist() == [2, 3, 3] and ch[3].tolist() == [3, 3, 3]       # padded by repeating the episode's last label
    assert ch[4].tolist() == [4, 5, 6] and ch[6].tolist() == [6, 6, 6] and ch[7].tolist() == [7, 8, 9]       # never crosses into the next episode


def test_normalizer_roundtrip():
    x = np.random.default_rng(0).standard_normal((50, 39)).astype(np.float32) * 3 + 1
    n = F.Normalizer(x); m = F.Normalizer.from_state(n.state())
    assert np.allclose(n(x), m(x)) and abs(n(x).mean()) < 1e-4


def _sample(base, proxy, o, x0, z=None, gamma=1.0):
    return F.sample_steered(base, o, x0, 6, proxy=proxy, z=z, gamma=None if z is None else torch.full((len(o),), float(gamma)))


def test_null_context_gives_exactly_zero_steering_and_masks_rows():
    base, proxy, bank, _ = tiny_nets(); torch.manual_seed(1)
    o, x0 = torch.randn(5, 39), torch.randn(5, 32); z = torch.randn(5, 4); z[1] = 0; z[3] = 0
    unsteered = _sample(base, None, o, x0)
    mixed = _sample(base, proxy, o, x0, z)
    assert torch.equal(mixed[1], unsteered[1]) and torch.equal(mixed[3], unsteered[3])                     # exactly zero steering for null rows
    assert not torch.equal(mixed[0], unsteered[0])
    assert torch.equal(_sample(base, proxy, o, x0, torch.zeros(5, 4)), unsteered)                          # all-null batch == unsteered
    assert torch.equal(_sample(base, proxy, o, x0, z, gamma=0.0), unsteered)                               # gamma 0 == unsteered


def test_batched_steering_equals_per_row_and_is_clamped():
    base, proxy, bank, _ = tiny_nets(); torch.manual_seed(2)
    o, x0, z = torch.randn(6, 39), torch.randn(6, 32), torch.randn(6, 4)
    full = _sample(base, proxy, o, x0, z)
    rows = torch.cat([_sample(base, proxy, o[i:i + 1], x0[i:i + 1], z[i:i + 1]) for i in range(6)])
    assert torch.allclose(full, rows, atol=1e-5) and float(full.abs().max()) <= 1.0


def test_gamma_scales_the_steering_term_linearly_in_the_velocity():
    """One Euler step with K=1: x1 = x0 + v_base + gamma * d, so (x1(gamma=2) - x1(0)) == 2 * (x1(gamma=1) - x1(0)) before clamping."""
    base, proxy, bank, _ = tiny_nets(); torch.manual_seed(3)
    o, x0, z = torch.randn(4, 39), torch.randn(4, 32) * 0.01, torch.randn(4, 4)
    for q in base.parameters(): q.data.mul_(0.01)                                                           # keep the one-step results inside [-1, 1] (no clamping)
    x = [F.sample_steered(base, o, x0, 1, proxy=proxy, z=z, gamma=torch.full((4,), g)) for g in (0.0, 1.0, 2.0)]
    assert float((x[1] - x[0]).abs().max()) > 1e-2 and float(x[2].abs().max()) < 1.0                       # steering is non-trivial and unclamped
    assert torch.allclose(x[2] - x[0], 2 * (x[1] - x[0]), atol=1e-6)


def test_proxy_save_load_roundtrip(tmp_path):
    base, proxy, bank, _ = tiny_nets()
    PX.save_proxy(str(tmp_path / "p.pt"), proxy, bank, 32, 2)
    p2, b2 = PX.load_proxy(str(tmp_path / "p.pt"), h=8)
    o, x, t, z = torch.randn(3, 39), torch.randn(3, 32), torch.rand(3), torch.randn(3, 4)
    assert torch.equal(proxy(o, x, t, z), p2(o, x, t, z)) and b2.names == bank.names and torch.equal(b2.E, bank.E)
    assert bank.vectors().shape == (len(bank.names) + 1, 4) and float(bank.vectors()[0].abs().sum()) == 0.0          # row 0 = null context


# ------------------------------------------------------------------ engine on the scripted fake simulator
def _engine(n_slots=4, h=8, exec_len=4, horizon=30):
    base, proxy, bank, nrm = tiny_nets(h=h)
    return RO.RolloutEngine(FakeVec(n_slots), base, proxy, nrm, "cpu", horizon=horizon, chunk_h=h, exec_len=exec_len, euler_steps=3), bank


def test_success_detection_and_stopping_rules():
    eng, _ = _engine()
    full, s0, s3, never = eng.run([RO.Job("reach-v3", 7, 1), RO.Job("reach-v3", 7, 2, stop_after_success=0), RO.Job("reach-v3", 7, 3, stop_after_success=3), RO.Job("reach-v3", 10 ** 6, 4)])
    assert full.success == 1.0 and full.t_success == 6 and len(full.act) == 30                              # task k=7: first success on the 7th step (index 6); runs full horizon
    assert s0.t_success == 6 and len(s0.act) == 7 and len(s0.obs) == 8                                      # stops at the success step; obs has T+1 rows
    assert s3.t_success == 6 and len(s3.act) == 10                                                          # stops 3 steps after
    assert never.success == 0.0 and never.t_success == -1 and len(never.act) == 30
    assert np.isclose(full.dense, full.rew.sum()) and full.act.shape == (30, 4) and full.obs.shape == (31, 39)


def test_results_come_back_in_job_order_with_few_slots():
    eng, _ = _engine(n_slots=2)
    jobs = [RO.Job("reach-v3", 3 + i, i, tag=i) for i in range(7)]
    out = eng.run(jobs)
    assert [e.job.tag for e in out] == list(range(7)) and [e.t_success for e in out] == [2 + i for i in range(7)] and eng.vec.n_slots == 2


def test_episode_is_independent_of_batch_composition_and_slot_count():
    eng, bank = _engine(n_slots=1); eng4, _ = _engine(n_slots=4)
    z = bank.vectors()[2].numpy()
    probe = RO.Job("push-v3", 10 ** 6, 123, z=z)
    alone = eng.run([probe])[0]
    crowd = eng4.run([RO.Job("reach-v3", 5, 1), probe, RO.Job("door-open-v3", 9, 2, z=bank.vectors()[1].numpy()), RO.Job("sweep-v3", 3, 3)])[1]
    assert np.allclose(alone.act, crowd.act, atol=1e-4)                                                     # same job seed -> same noise -> same actions
    again = eng.run([probe])[0]
    assert np.array_equal(alone.act, again.act)                                                             # deterministic


def test_chunk_recording_and_replan_cadence():
    eng, bank = _engine(horizon=20)
    ep = eng.run([RO.Job("reach-v3", 10 ** 6, 5, z=bank.vectors()[1].numpy(), record_chunks=True)])[0]
    assert len(ep.chunks) == 5 and ep.chunks[0][1].shape == (8 * 4,) and ep.chunks[0][0].shape == (39,)    # horizon 20 / exec_len 4 = 5 replans
    assert np.array_equal(ep.act[:4], ep.chunks[0][1].reshape(8, 4)[:4].numpy()) and ep.chunks[0][2] is not None
    assert eng.run([RO.Job("reach-v3", 10 ** 6, 5)])[0].chunks is None


def test_ledger_counts_episodes_by_category():
    from metasteer.runtime import Ledger
    eng, _ = _engine(); eng.ledger = Ledger()
    eng.run([RO.Job("reach-v3", 3, i) for i in range(5)], "adapt"); eng.run([RO.Job("reach-v3", 3, 0)], "eval")
    assert eng.ledger.snapshot() == {"adapt": 5, "eval": 1} and eng.ledger.total == 6


def test_context_dimension_mismatch_is_rejected():
    eng, _ = _engine()
    with pytest.raises(ValueError): eng.run([RO.Job("reach-v3", 3, 0, z=np.zeros(9, np.float32))])


# ------------------------------------------------------------------ real simulator
@pytest.mark.sim
def test_goal_is_visible_after_stepping(tasks):
    from metasteer.envs import meta_world as MW
    env, o0 = MW.reset_env(MW.make_env("reach-v3"), tasks["reach-v3"][0], seed=1)
    assert np.abs(o0[36:39]).sum() > 0
    o1 = env.step(np.zeros(4, np.float32))[0]
    assert np.allclose(o1[36:39], o0[36:39], atol=1e-5)                                                     # the testbed's goal-zeroing quirk must stay fixed


@pytest.mark.sim
def test_real_sim_matches_between_inline_and_worker_processes(tasks):
    from metasteer.envs import vec as V
    base, proxy, bank, nrm = tiny_nets()
    jobs = [RO.Job(f, tasks[f][i], 10 + i, z=bank.vectors()[1 + i % 3].numpy() if i % 2 else None, stop_after_success=None) for i, f in enumerate(["reach-v3", "push-v3", "reach-v3", "door-open-v3"])]
    res = {}
    for nw in (0, 2):
        vec = V.VecMetaWorld(nw, 4, "spawn")
        try: res[nw] = RO.RolloutEngine(vec, base, proxy, nrm, "cpu", horizon=40).run(jobs)
        finally: vec.close()
    for a, b in zip(res[0], res[2]):
        assert a.success == b.success and np.allclose(a.obs, b.obs, atol=1e-5) and np.isclose(a.dense, b.dense, rtol=1e-4)
