"""Link (or, where symlinks are not allowed, copy) the Meta-World mesh and texture folders next to the kitchen assets."""

import os, shutil


def ensure(here):
    import metaworld

    src = os.path.join(os.path.dirname(metaworld.__file__), "assets")
    for n in ("objects", "scene", "textures"):
        dst = os.path.join(here, "assets", n)
        if os.path.exists(dst) and (os.path.islink(dst) or os.path.isdir(dst)):
            continue
        if os.path.islink(dst) or os.path.isfile(dst):
            os.remove(dst)
        try:
            os.symlink(os.path.join(src, n), dst, target_is_directory=True)
        except OSError:
            shutil.copytree(os.path.join(src, n), dst)
