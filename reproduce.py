"""Cross-platform launcher (Windows, macOS, Linux). Same commands as reproduce.sh.

usage: python reproduce.py table | smoke | check TASK | check test | check ood | run TASK | train      (WORKERS=2 by default)
"""

import os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
USAGE = (
    "usage: python reproduce.py table | smoke | check TASK|test|ood | run TASK | train"
)


def main(argv):
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    if sys.platform.startswith("linux"):
        env.setdefault("MUJOCO_GL", "osmesa")
    workers = env.get("WORKERS", "2")
    cmd, arg = (argv + ["table"])[0], argv[1] if len(argv) > 1 else None
    scripts = {
        "table": ["verify.py"],
        "smoke": ["smoke_test.py"],
        "train": ["train.py"],
    }
    if cmd in scripts:
        args = scripts[cmd]
    elif cmd == "check" and arg:
        args = ["check.py", arg, workers]
    elif cmd == "run" and arg:
        args = ["run_task.py", arg]
    else:
        sys.exit(USAGE)
    args[0] = os.path.join(ROOT, "src", args[0])
    sys.exit(subprocess.call([sys.executable] + args, cwd=ROOT, env=env))


if __name__ == "__main__":
    main(sys.argv[1:])
