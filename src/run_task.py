"""Run the full 520-episode adaptation on any one Meta-World or kitchen task, then render demo clips of it."""
import sys, os, json
task = sys.argv[1]; video = "--no-video" not in sys.argv
HELDOUT = {"bin-picking-v3", "box-close-v3", "door-lock-v3", "door-unlock-v3", "hand-insert-v3"}
mode = "test" if task in HELDOUT else "ood" if task.startswith("kt-") else "train"
sys.argv = ["evaluate.py", mode, task, "1"]
import evaluate as ev
ev.OUT = f"{ev.ROOT}/runs/{mode}"; os.makedirs(ev.OUT, exist_ok=True)
if os.path.exists(f"{ev.OUT}/{task}.json"): os.remove(f"{ev.OUT}/{task}.json")
if mode == "train" and task not in json.load(open(os.path.join(ev.ROOT, "data", "splits.json")))["fold0"]["support30"]:
    sys.exit(f"unknown task '{task}': use one of the 50 Meta-World ML45 names (see README) or kt-mug-plate, kt-mug-shelf, kt-mug-drawer, kt-plate-shelf, kt-open-and-stow")
print(f"{task} ({mode}) ..."); print(ev.job(task)[1])
ship = f"{ev.ROOT}/results/{mode}/{task}.json"
if os.path.exists(ship):
    a, b = json.load(open(ship)), json.load(open(f"{ev.OUT}/{task}.json")); print("shipped result reproduced exactly:", all(a[k] == b[k] for k in ("null_eval", "BASE")))
if video:
    import render_clips; print("videos:", render_clips.render(ev, task, os.environ.get("DEMO_OUT", os.path.join(ev.ROOT, "videos"))))
