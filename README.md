# MetaSteer

Test-time adaptation of a frozen goal-conditioned flow-matching policy on Meta-World. At test time a 17-number steering vector (a 16-d context plus a gain) is chosen using only the binary success flag and a fixed budget of 520 episodes. No task id, no expert, no reward other than success.

Authors: Yonnas Mesfin Alemu, Jinson Antony Jimmy, Shankar Soma (University of Maryland).

## Quick start

```bash
git clone <this repo> && cd <this repo>
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
./reproduce.sh table        # instant: prints the stored headline numbers
./reproduce.sh smoke        # ~1 min: checks the checkpoints and the simulator work
./reproduce.sh check door-unlock-v3   # ~8 min: recomputes a held-out task from scratch
```

Python 3.13, CPU only. Trained checkpoints are in `checkpoints/`, so nothing needs training. On a headless machine MuJoCo renders with OSMesa (`libosmesa6` on Debian/Ubuntu); set `MUJOCO_GL=egl` if you have EGL instead.

## Reproduce the numbers

`table` only prints the stored result files. The commands that actually verify the claims are `check` and `run`: they load `checkpoints/final.pt`, redo the full 520-episode adaptation in the simulator, write fresh outputs to `runs/` (never to `results/`), and compare every per-episode outcome and every per-instance score with the shipped files.

| Command | What it does | Time (2 CPUs) |
|---|---|---|
| `./reproduce.sh table` | Prints the tables below from the stored `results/` (a summary, not a check) | instant |
| `./reproduce.sh smoke` | Loads the checkpoints, rolls out two vectors on 3 held-out episodes | ~1 min |
| `./reproduce.sh check door-unlock-v3` | Recomputes one task from scratch and prints the fresh and shipped numbers side by side | ~8 min |
| `./reproduce.sh check test` | The same for all 5 held-out Meta-World tasks | ~25 min |
| `./reproduce.sh check ood` | The same for all 5 kitchen tasks | ~25 min |
| `./reproduce.sh run TASK` | Any of the 50 Meta-World tasks or the 5 kitchen tasks: fresh run, demo videos, and a comparison with the shipped result when one exists | ~8 min |
| `./reproduce.sh train` | Optional: retrain base policy, steerer and planner from the demonstrations | hours |

On our machine the fresh run agrees with the shipped result in every field, including the log of every adaptation episode. Other CPUs or MuJoCo builds may differ in the last digits, in which case `check` lists the differing fields.

### Headline results (success rate on 20 reserved instances per task, mean over tasks)

| Task set | Unsteered | After the 104-episode scan | After 520 episodes |
|---|---|---|---|
| Meta-World ML45 held-out test (5 tasks) | 0.25 | 0.38 | **0.62** |
| Kitchen out-of-distribution (5 tasks) | 0.13 | 0.22 | **0.44** |

Three tasks stay at 0.00: bin-picking, kt-mug-shelf and kt-open-and-stow. The learned-planner variant (labelled `OURS` in the JSON files) scores 0.59 and 0.39, so it did not beat the simple success-only system; we report it as a negative result. Everything is single-seed.

## Run any single task with videos

```bash
./reproduce.sh run door-unlock-v3
./reproduce.sh run kt-mug-plate
./reproduce.sh run reach-v3
```

`TASK` can be any of the 50 Meta-World ML45 tasks or one of the five kitchen tasks (`kt-mug-plate`, `kt-mug-shelf`, `kt-mug-drawer`, `kt-plate-shelf`, `kt-open-and-stow`). The command adapts for 520 episodes, prints null, post-scan and final success rates, then writes to `videos/`:

- the first attempt (before anything is learned),
- the first successful attempt,
- the last successful attempt, or the last attempt if none ever succeeded,
- `<task>_summary.mp4`, the three clips joined.

Held-out tasks: `bin-picking-v3`, `box-close-v3`, `door-lock-v3`, `door-unlock-v3`, `hand-insert-v3`. These are never seen in training and are the real test. The other 45 Meta-World tasks are the training families, so the policy has seen them and unsteered success on them is high; use them to see the system work, not as evidence.

<details><summary>All 45 training-family task names</summary>

assembly-v3, basketball-v3, button-press-topdown-v3, button-press-topdown-wall-v3, button-press-v3, button-press-wall-v3, coffee-button-v3, coffee-pull-v3, coffee-push-v3, dial-turn-v3, disassemble-v3, door-close-v3, door-open-v3, drawer-close-v3, drawer-open-v3, faucet-close-v3, faucet-open-v3, hammer-v3, handle-press-side-v3, handle-press-v3, handle-pull-side-v3, handle-pull-v3, lever-pull-v3, peg-insert-side-v3, peg-unplug-side-v3, pick-out-of-hole-v3, pick-place-v3, pick-place-wall-v3, plate-slide-back-side-v3, plate-slide-back-v3, plate-slide-side-v3, plate-slide-v3, push-back-v3, push-v3, push-wall-v3, reach-v3, reach-wall-v3, shelf-place-v3, soccer-v3, stick-pull-v3, stick-push-v3, sweep-into-v3, sweep-v3, window-close-v3, window-open-v3
</details>

## Layout

| Path | Contents |
|---|---|
| `src/evaluate.py` | The adaptation procedure: retrieval over the context bank, then success-only search; writes `results/<mode>/<task>.json` |
| `src/check.py`, `src/run_task.py`, `src/render_clips.py` | Verification against shipped results, single-task runner, demo-video renderer |
| `src/train.py`, `src/planner.py` | Training of all stages; the learned planner (the negative-result variant) |
| `src/verify.py`, `src/smoke_test.py` | Result tables and the install check |
| `src/baselines.py`, `src/analysis.py`, `src/null_eval.py` | Controlled comparisons (random search, search without retrieval, shuffled success, leave-nearest-out, oracle bank, extra seeds) and the tables in `docs/analysis.md`; optional, about 2 hours |
| `src/kitchen/` | The five kitchen tasks |
| `checkpoints/` | `final.pt` (the only file evaluation loads), its components, and the cached training rollouts |
| `results/` | Per-task JSON behind every reported number; `results/ablations/` holds the controlled comparisons |
| `data/`, `cache/` | Expert demonstrations and cached task instances for training |
| `meta-steer/` | Earlier research code and its experiments. `src/` imports its `msteer` library |
| `docs/` | `exp_log.md` (chronological experiment log) and `design_notes.md` |

## Method in one paragraph

A base flow-matching policy (39-d state including the goal, action chunks of 8 of which 4 are executed, 10 Euler steps) is trained on expert demonstrations of the 45 training families and then frozen. A small FiLM steering network, conditioned on a 16-d context, adds a velocity correction inside the denoising loop; one context per training family forms a bank of 45. At test time the system scores the 45 bank vectors plus the null vector with successive halving (104 episodes), then runs a rank-based evolution strategy over the 16-d context and the gain until the 520-episode budget is spent. The only feedback is the environment's success flag.

## Notes on the held-out protocol

`evaluate.py test` refuses to run unless `docs/exp_log.md` contains a declaration matching the hash of the checkpoint and evaluation code. This is a research-process guard, not security. The declaration for this release is the last entry of `docs/exp_log.md`; the repository was reorganised after the original look and was re-declared there, with exact reproduction of the shipped numbers as the check.
