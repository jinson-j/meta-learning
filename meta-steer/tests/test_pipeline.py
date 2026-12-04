"""End-to-end CPU smoke of every stage through the CLI, plus a guarded held-out DRY RUN: the real held-out environments are replaced by a train-family stand-in
(monkeypatched in-process), so the declaration -> authorisation -> evaluation plumbing is exercised without ever instantiating a real held-out family."""
import csv, json, os, pytest
from metasteer import cli
from metasteer.data import heldout
from metasteer.data.splits import HELDOUT_NAMES
from metasteer.envs import meta_world

SMOKE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "smoke.yaml")
pytestmark = [pytest.mark.sim, pytest.mark.slow]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("smoke")
    args = ["--config", SMOKE, "--run-dir", str(d / "run"), "--set", "env.n_workers=0", "--set", f"paths.exp_log={d / 'exp_log.md'}", "--set", f"paths.cache_dir={os.path.join(os.path.dirname(SMOKE), '..', 'cache')}"]
    out = cli.main(["all", "--controls"] + args)
    return d, args, out


def test_all_stages_produce_artifacts_and_consistent_accounting(run):
    d, args, out = run
    ck = d / "run" / "ckpt"
    for f in ("base.pt", "proxy.pt", "phi_pretrained.pt", "phi.pt", "gate.pt", "meta_state.pt"):
        assert (ck / f).exists(), f
    assert (d / "run" / "demos" / "demos_reach-v3.npz").exists() and not (d / "exp_log.md").exists()           # `all` never declares / touches held-out
    assert out["meta"]["iterations"] == 3 and out["phi"]["val_pair_acc"] is not None
    rows = list(csv.DictReader(open(d / "run" / "results" / "eval_reserve.csv")))
    assert {r["split"] for r in rows} == {"train"} and {r["group"] for r in rows} == {"reserve"} and {r["control"] for r in rows} == {"true", "shuffled"}
    assert {r["family"] for r in rows} == {"button-press-v3", "sweep-v3"} and {int(r["episodes"]) for r in rows} == {1, 9}      # n_probe=1; 1 + 2 rounds * (M=1 * G=4)
    L = [json.loads(l) for l in open(d / "run" / "logs" / "meta.jsonl")]
    meta = [r for r in L if r.get("stage") == "meta"]; assert [r["it"] for r in meta] == [0, 1, 2] and meta[0]["key_mode"] == "true" and meta[1]["key_mode"] == "phi"
    assert any(r.get("stage") == "test" for r in L)                                                              # test phase ran (eval_every=3)
    led = meta[-1]["ledger"]; assert led["adapt"] == 3 * 2 * 2 * 4 * 1 and led["post"] == 3 * 2 * 4 and led["probe"] == 3 * 2


def test_status_and_phi_source_ablation(run, capsys):
    d, args, out = run
    cli.main(["status"] + args); assert "present" in capsys.readouterr().out
    o = cli.main(["eval-reserve", "--set", "eval.phi_source=pretrained", "--set", "gate.enabled=false"] + args)
    assert os.path.exists(o["csv"])                                                                              # ablation path (pretrained Phi, no gate) runs


def test_guarded_heldout_dry_run(run, monkeypatch):
    d, args, out = run
    real_make, real_load = meta_world.make_env, meta_world.load_tasks
    seen = {"load_test": 0, "make_test": 0}

    def fake_load(split="train", cache_dir="cache", task_seed=0, token=None):
        if split == "test":
            heldout.require(token); seen["load_test"] += 1
            t = real_load("train", cache_dir, task_seed)["reach-v3"]
            return {n: t for n in HELDOUT_NAMES}
        return real_load(split, cache_dir, task_seed, token)

    def fake_make(name, split="train"):
        if split == "test":
            seen["make_test"] += 1; return real_make("reach-v3", "train")                 # stand-in: a TRAIN env (the real held-out env is never built)
        return real_make(name, split)

    monkeypatch.setattr(meta_world, "load_tasks", fake_load); monkeypatch.setattr(meta_world, "make_env", fake_make)
    with pytest.raises(SystemExit): cli.main(["heldout-eval"] + args)                                         # no declaration id
    with pytest.raises(heldout.HeldoutError): cli.main(["heldout-eval", "--declaration", "HL-001"] + args)    # nothing declared yet
    assert seen == {"load_test": 0, "make_test": 0}
    did = cli.main(["heldout-declare", "--purpose", "dry run of the plumbing", "--measure", "success vs episodes", "--rule", "none: plumbing test"] + args)["declaration"]
    assert did == "HL-001" and "DECLARED" in open(d / "exp_log.md").read()
    with pytest.raises(heldout.HeldoutError): cli.main(["heldout-eval", "--declaration", did, "--set", "eval.rounds=1", "--set", "eval.checkpoints=[0,1]"] + args)      # config changed after declaring
    o = cli.main(["heldout-eval", "--declaration", did] + args)
    assert seen["load_test"] == 1 and seen["make_test"] >= 1 and f"{did} status: CONSUMED" in open(d / "exp_log.md").read()
    rows = list(csv.DictReader(open(o["csv"])))
    assert {r["split"] for r in rows} == {"test"} and {r["family"] for r in rows} == set(HELDOUT_NAMES) and {r["group"] for r in rows} == {"heldout"}
    with pytest.raises(heldout.HeldoutError): cli.main(["heldout-eval", "--declaration", did] + args)         # a declared look is single-use
