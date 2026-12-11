"""Environment patch that makes the kitchen and custom tasks available to the evaluation pipeline."""

import os, sys, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cx_envs as CX, kitchen_envs as KT


def enable_cx():
    from msteer import envs

    if getattr(envs, "_cx_patched", False):
        return
    og, ol = envs.get_env, envs.load_tasks
    cache = {n: CX.make_tasks(n) for n in CX.NAMES + CX.EXTRA}
    cache.update({n: KT.make_tasks(n) for n in KT.TASKS})
    KTN = set(KT.TASKS)

    def get_env(name):
        if name in CX.NAMES + CX.EXTRA or name in KTN:
            if name not in envs._ENVS:
                envs._ENVS[name] = KT.KtEnv(name) if name in KTN else CX.CxEnv(name)
            return envs._ENVS[name]
        return og(name)

    def load_tasks():
        d = dict(ol())
        d.update(cache)
        return d

    envs.get_env, envs.load_tasks, envs._cx_patched = get_env, load_tasks, True
