"""Replay logged adaptation episodes of one task and write captioned mp4 clips: first attempt, first success, last success (or last attempt)."""

import os, sys, json

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
import numpy as np, torch, imageio, mujoco
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    for f in (
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
        "arial.ttf",
    ):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def frames_of(ev, sy, v, ti, seed, T=200, size=480, camera="corner"):
    task = sy.pool[ti % len(sy.pool)]
    pol = sy.pol(v, seed)
    env, obs = ev.envs.reset(sy.name, task, seed % 100000)
    pol.reset()
    r = mujoco.Renderer(env.model, size, size)
    fr = []
    first = None
    for t in range(T):
        a = np.clip(pol.act(obs), -1, 1).astype(np.float32)
        obs, _, _, _, info = env.step(a)
        obs = obs.astype(np.float32)
        r.update_scene(env.data, camera=camera)
        fr.append(np.rot90(r.render(), 2).copy())
        if info.get("success", 0) > 0 and first is None:
            first = t
    return fr, first


def caption(fr, label, first):
    f1, f2 = _font(26), _font(20)
    out = []
    for t, f in enumerate(fr):
        im = Image.fromarray(f).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        d.rectangle([0, 0, im.size[0], 58], fill=(250, 250, 250, 230))
        d.text((14, 12), label, font=f1, fill=(31, 41, 51, 255))
        done = first is not None and t >= first
        txt, col = (
            ("Success", (47, 109, 181, 255))
            if done
            else (
                ("Running", (95, 107, 118, 255))
                if t < len(fr) - 1
                else ("Failed", (196, 87, 45, 255))
            )
        )
        d.text((im.size[0] - 14, 16), txt, font=f2, fill=col, anchor="ra")
        out.append(np.array(Image.alpha_composite(im, ov).convert("RGB")))
    return out


def render(ev, task, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    log = json.load(open(f"{ev.OUT}/{task}.json"))["logB"]
    n = len(log)
    sy = ev.Sys(task)
    wins = [i for i, e in enumerate(log) if e["o"][5] > 0]
    picks = [0]
    if wins:
        if wins[0] != 0:
            picks.append(wins[0])
        late = [i for i in wins if i >= int(0.8 * n)]
        picks.append(late[-1] if late else wins[-1])
    else:
        picks.append(n - 1)
    picks = sorted(set(picks))
    allf = []
    paths = []
    for ep in picks:
        e = log[ep]
        fr, first = frames_of(ev, sy, torch.tensor(e["v"]), e["ti"], e["seed"])
        cf = caption(fr, f"Attempt {ep + 1} of {n}", first)
        allf += cf + [cf[-1]] * 20
        p = f"{out_dir}/{task}_attempt{ep + 1:03d}.mp4"
        imageio.mimsave(p, cf, fps=25, macro_block_size=1)
        paths.append(p)
        print(
            f"  attempt {ep + 1}: replay {'success' if first is not None else 'no success'}"
        )
    p = f"{out_dir}/{task}_summary.mp4"
    imageio.mimsave(p, allf, fps=25, macro_block_size=1)
    paths.append(p)
    return paths


if __name__ == "__main__":
    mode, task = sys.argv[1], sys.argv[2]
    sys.argv = ["evaluate.py", mode, task, "1"]
    import evaluate as ev

    ev.enable_envs()
    print(render(ev, task, os.environ.get("DEMO_OUT", os.path.join(ev.ROOT, "videos"))))
