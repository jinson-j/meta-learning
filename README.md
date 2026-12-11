# MetaSteer

Test-time adaptation of a frozen goal-conditioned flow-matching policy on Meta-World. At test time a 17-number steering vector is chosen using only the binary success flag and a fixed budget of 520 episodes. No task id, no expert, no reward other than success.


## Quick start

```bash
# Linux / MacOS
git clone <this repo> && cd <this repo>
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Test specific tasks
./reproduce.sh check <task-name>   # recomputes a held-out task from scratch
./reproduce.sh run <task-name>   # recomputes a held-out task from scratch + videos

# Test entire ML45 test set
./reproduce.sh check test   # recomputes ML45 test set from scratch
./reproduce.sh run test   # recomputes ML45 test set from scratch + videos
```

```bash
# Windows
git clone <this repo> && cd <this repo>
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Test specific tasks
python reproduce.py check <task-name>   # recomputes a held-out task from scratch
python reproduce.py run <task-name>   # recomputes a held-out task from scratch + videos

# Test entire ML45 test set
python reproduce.py check test   # recomputes ML45 test set from scratch
python reproduce.py run test   # recomputes ML45 test set from scratch + videos
```

We use trained checkpoints which are in `checkpoints/`. On a headless machine MuJoCo renders with OSMesa (`libosmesa6` on Debian/Ubuntu); set `MUJOCO_GL=egl` if you have EGL instead.

## List of tasks names

<details><summary>All 45 training-family task names</summary>

assembly-v3, basketball-v3, button-press-topdown-v3, button-press-topdown-wall-v3, button-press-v3, button-press-wall-v3, coffee-button-v3, coffee-pull-v3, coffee-push-v3, dial-turn-v3, disassemble-v3, door-close-v3, door-open-v3, drawer-close-v3, drawer-open-v3, faucet-close-v3, faucet-open-v3, hammer-v3, handle-press-side-v3, handle-press-v3, handle-pull-side-v3, handle-pull-v3, lever-pull-v3, peg-insert-side-v3, peg-unplug-side-v3, pick-out-of-hole-v3, pick-place-v3, pick-place-wall-v3, plate-slide-back-side-v3, plate-slide-back-v3, plate-slide-side-v3, plate-slide-v3, push-back-v3, push-v3, push-wall-v3, reach-v3, reach-wall-v3, shelf-place-v3, soccer-v3, stick-pull-v3, stick-push-v3, sweep-into-v3, sweep-v3, window-close-v3, window-open-v3
</details>

<details><summary>The 5 held-out test task names</summary>

bin-picking-v3, box-close-v3, door-lock-v3, door-unlock-v3, hand-insert-v3
</details>

<details><summary>The 5 kitchen task names</summary>

kt-mug-shelf, kt-plate-shelf, kt-mug-plate, kt-mug-drawer, kt-open-and-stow
</details>