"""Simulator worker pool. Simulation is CPU-bound, policy inference is batched in the main process (on the GPU when there is one).

A *slot* is one concurrently running episode. Slot s lives on worker s % n_workers. Workers cache env objects per (split, family) and recycle them,
so changing the family of a slot costs a reset, not an env construction, when a spare env exists. n_workers=0 simulates inline (tests, debugging)."""
from __future__ import annotations
import multiprocessing as mp, traceback
import numpy as np
from metasteer.envs import meta_world


class _WorkerState:
    MAX_FREE = 8

    def __init__(self):
        self.free = {}         # (split, family) -> list of idle envs
        self.slot_env = {}     # slot -> ((split, family), env)
        self.n_free = 0

    def _release(self, slot):
        if slot in self.slot_env:
            key, env = self.slot_env.pop(slot)
            if self.n_free < self.MAX_FREE:
                self.free.setdefault(key, []).append(env)
                self.n_free += 1                                  # (envs beyond the cap are simply dropped and garbage-collected)

    def handle(self, msg):
        cmd, items = msg
        out = []
        if cmd == "reset":
            for slot, split, name, task, seed in items:
                self._release(slot)
                key = (split, name)
                lst = self.free.get(key)
                if lst:
                    env = lst.pop(); self.n_free -= 1
                else:
                    env = meta_world.make_env(name, split)
                env, obs = meta_world.reset_env(env, task, seed)
                self.slot_env[slot] = (key, env)
                out.append(obs)
        elif cmd == "step":
            for slot, action in items:
                _, env = self.slot_env[slot]
                obs, r, _term, _trunc, info = env.step(action)
                out.append((obs.astype(np.float32), float(r), bool(info.get("success", 0) > 0)))
        else:
            raise ValueError(f"unknown command {cmd!r}")
        return out


def _worker_main(conn):
    st = _WorkerState()
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        try:
            conn.send(("ok", st.handle(msg)))
        except Exception:
            conn.send(("err", traceback.format_exc()))
    conn.close()


class VecMetaWorld:
    def __init__(self, n_workers=2, n_slots=8, mp_start="spawn"):
        self.n_slots = n_slots
        self.nw = max(1, n_workers)
        self.inline = n_workers == 0
        self.conns, self.procs = [], []
        if self.inline:
            self._state = _WorkerState()
        else:
            ctx = mp.get_context(mp_start)
            for _ in range(n_workers):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_worker_main, args=(child,), daemon=True)
                p.start(); child.close()
                self.conns.append(parent); self.procs.append(p)

    def _call(self, cmd, items):
        """items: list of tuples whose first element is the slot. Returns {slot: result}."""
        if not items:
            return {}
        if self.inline:
            return {it[0]: r for it, r in zip(items, self._state.handle((cmd, items)))}
        groups = [[] for _ in range(self.nw)]
        for it in items:
            groups[it[0] % self.nw].append(it)
        sent = []
        for w, g in enumerate(groups):
            if g:
                self.conns[w].send((cmd, g)); sent.append(w)
        out = {}
        for w in sent:
            status, payload = self.conns[w].recv()
            if status == "err":
                raise RuntimeError(f"simulator worker {w} failed:\n{payload}")
            for it, r in zip(groups[w], payload):
                out[it[0]] = r
        return out

    def reset(self, items):
        """items: [(slot, split, family, task, env_seed)] -> {slot: obs}"""
        return self._call("reset", items)

    def step(self, items):
        """items: [(slot, action(4,))] -> {slot: (obs, reward, success_flag)}"""
        return self._call("step", items)

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.conns, self.procs = [], []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
