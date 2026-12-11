"""Run the full 520-episode adaptation on one Meta-World or kitchen task (or the whole test / ood set), then render demo clips."""

import sys, os, json

task = sys.argv[1]
video = "--no-video" not in sys.argv
GROUPS = {
    "test": [
        "bin-picking-v3",
        "box-close-v3",
        "door-lock-v3",
        "door-unlock-v3",
        "hand-insert-v3",
    ],
    "ood": [
        "kt-mug-shelf",
        "kt-plate-shelf",
        "kt-mug-plate",
        "kt-mug-drawer",
        "kt-open-and-stow",
    ],
}
if task in GROUPS:
    import subprocess

    for t in GROUPS[task]:
        subprocess.call([sys.executable, os.path.abspath(__file__), t] + sys.argv[2:])
    sys.exit(0)
HELDOUT = {
    "bin-picking-v3",
    "box-close-v3",
    "door-lock-v3",
    "door-unlock-v3",
    "hand-insert-v3",
}
mode = "test" if task in HELDOUT else "ood" if task.startswith("kt-") else "train"
sys.argv = ["evaluate.py", mode, task, "1"]
import evaluate as ev

ev.OUT = f"{ev.ROOT}/runs/{mode}"
os.makedirs(ev.OUT, exist_ok=True)
if os.path.exists(f"{ev.OUT}/{task}.json"):
    os.remove(f"{ev.OUT}/{task}.json")
if (
    mode == "train"
    and task
    not in json.load(open(os.path.join(ev.ROOT, "data", "splits.json")))["fold0"][
        "support30"
    ]
):
    sys.exit(
        f"unknown task '{task}': use one of the 50 Meta-World ML45 names (see README) or kt-mug-plate, kt-mug-shelf, kt-mug-drawer, kt-plate-shelf, kt-open-and-stow"
    )
print(f"{task} ({mode}) ...")
print(ev.job(task)[1])
if video:
    import render_clips

    print(
        "videos:",
        render_clips.render(
            ev, task, os.environ.get("DEMO_OUT", os.path.join(ev.ROOT, "videos"))
        ),
    )
