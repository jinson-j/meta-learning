"""Custom grasping environments for the out-of-distribution study. NEW scenes, objects and success rules written here (not Meta-World tasks), on Meta-World's own Sawyer arm + gripper and its 39-d observa"""

import os, zlib, numpy as np
from scipy.spatial.transform import Rotation
from gymnasium.spaces import Box
from metaworld.sawyer_xyz_env import SawyerXYZEnv

HERE = os.path.dirname(os.path.abspath(__file__))
AST = os.path.join(HERE, "assets", "sawyer_xyz")
T = 200
exec(open(os.path.join(HERE, "asset_links.py")).read())
ensure(HERE)
HEAD = '<mujoco>\n<include file="../scene/basic_scene.xml"/>\n<include file="../objects/assets/block_dependencies.xml"/>\n<include file="../objects/assets/xyz_base_dependencies.xml"/>\n<worldbody>\n<include file="../objects/assets/xyz_base.xml"/>\n'
TAIL = (
    '<site name="goal" pos="0.1 0.8 0.2" size="0.02" rgba="0 0 0.8 1"/>\n</worldbody>\n<actuator>\n<position ctrllimited="true" ctrlrange="-1 1" joint="r_close" kp="400" user="1"/>\n'
    '<position ctrllimited="true" ctrlrange="-1 1" joint="l_close" kp="400" user="1"/>\n</actuator>\n<equality>\n<weld body1="mocap" body2="hand" solref="0.02 1"></weld>\n</equality>\n</mujoco>\n'
)
GEOM = 'solimp="0.99 0.99 0.01" solref="0.01 1" contype="1" conaffinity="1" friction="1 0.1 0.002" condim="4" material="block_wood"'
SHAPES = {
    "cube": ("box", "0.02 0.02 0.02", 0.02),
    "cylinder": ("cylinder", "0.018 0.045", 0.045),
    "sphere": ("sphere", "0.02", 0.02),
    "plate": ("box", "0.035 0.025 0.01", 0.01),
}


def body(name, joint, typ, size, z, rgba, mass=0.75):
    return (
        f'<body name="{name}" pos="0 0.6 {z}"><joint name="{joint}" type="free" limited="false" damping="0." armature="0."/><inertial pos="0 0 0" mass="{mass}" diaginertia="8.8e-04 8.8e-04 8.8e-04"/>'
        f'<geom name="{name}Geom" type="{typ}" size="{size}" rgba="{rgba}" {GEOM}/></body>\n'
    )


def bin_xml():
    return (
        '<body name="bin" pos="0 0.8 0">'
        + "".join(
            f'<geom type="box" pos="{p}" size="{s}" rgba="0.6 0.4 0.2 1" contype="1" conaffinity="1" friction="1 0.1 0.002"/>'
            for p, s in (
                ("0 0 .0025", ".07 .07 .0025"),
                (".0725 0 .025", ".0025 .07 .025"),
                ("-.0725 0 .025", ".0025 .07 .025"),
                ("0 .0725 .025", ".075 .0025 .025"),
                ("0 -.0725 .025", ".075 .0025 .025"),
            )
        )
        + '</body>\n'
    )


def scene(task):
    k = task.split("-")[-1]
    if task.startswith("cx-pick-"):
        typ, size, z = SHAPES[k]
        return HEAD + body("obj", "objjoint", typ, size, z, "1 0 0 1") + TAIL
    if task in ("cx-place-bin", "cx-place-bin-clutter"):
        x = (
            HEAD
            + body("obj", "objjoint", "box", "0.02 0.02 0.02", 0.02, "1 0 0 1")
            + bin_xml()
        )
        if task.endswith("clutter"):
            x += body(
                "d1", "d1joint", "box", "0.02 0.02 0.02", 0.02, "0.2 0.6 0.2 1", 0.3
            ) + body(
                "d2", "d2joint", "box", "0.02 0.02 0.02", 0.02, "0.2 0.2 0.6 1", 0.3
            )
        return x + TAIL
    if task.startswith("cx-stack2"):
        return (
            HEAD
            + body("obj", "objjoint", "box", "0.02 0.02 0.02", 0.02, "1 0 0 1")
            + body(
                "tower",
                "towerjoint",
                "box",
                "0.025 0.025 0.02",
                0.02,
                "0 0.5 0.9 1",
                2.0,
            )
            + TAIL
        )
    raise KeyError(task)


NAMES = [
    "cx-pick-cube",
    "cx-pick-cylinder",
    "cx-pick-sphere",
    "cx-pick-plate",
    "cx-place-bin",
    "cx-place-bin-clutter",
    "cx-stack2",
]
EXTRA = ["cx-stack2-pos"]


def make_tasks(name, n=50):
    name = name.replace("-pos", "")
    rng = np.random.default_rng(zlib.crc32(("CX" + name).encode()) % (1 << 30))
    out = []
    k = name.split("-")[-1]
    z0 = SHAPES[k][2] if name.startswith("cx-pick-") else 0.02
    for i in range(n):
        o = np.array([rng.uniform(-0.1, 0.1), rng.uniform(0.6, 0.67), z0])
        if name.startswith("cx-pick-"):
            while True:
                g = np.array(
                    [
                        rng.uniform(-0.1, 0.1),
                        rng.uniform(0.8, 0.9),
                        rng.uniform(0.05, 0.3),
                    ]
                )
                if np.linalg.norm(g[:2] - o[:2]) > 0.15:
                    break
            out.append(dict(i=i, obj=o, goal=g))
        elif name.startswith("cx-place-bin"):
            b = np.array([rng.uniform(-0.08, 0.08), rng.uniform(0.8, 0.86)])
            d = [
                np.array([rng.uniform(-0.1, 0.1), rng.uniform(0.7, 0.75), 0.02])
                for _ in range(2)
            ]
            out.append(
                dict(
                    i=i,
                    obj=o,
                    bin=b,
                    goal=np.array([b[0], b[1], 0.06]),
                    **(dict(clutter=d) if name.endswith('clutter') else {}),
                )
            )
        else:
            b = np.array([rng.uniform(-0.1, 0.1), rng.uniform(0.72, 0.78), 0.02])
            while abs(b[0] - o[0]) < 0.07:
                b[0] = rng.uniform(-0.1, 0.1)
            out.append(dict(i=i, obj=o, base=b, goal=b + np.array([0, 0, 0.04])))
    return out


class CxEnv(SawyerXYZEnv):
    def __init__(self, name):
        self.cx_name = name
        path = os.path.join(AST, f"{name.replace('-', '_')}.xml")
        if not os.path.exists(path):
            open(path, "w").write(scene(name))
        self._xml = path
        self._task = None
        super().__init__(
            hand_low=(-0.5, 0.40, 0.05), hand_high=(0.5, 1, 0.5), render_mode=None
        )
        self.init_config = dict(hand_init_pos=np.array([0, 0.6, 0.2]))
        self.hand_init_pos = self.init_config["hand_init_pos"]
        self.goal_space = Box(
            np.array((-0.3, 0.5, 0.0)), np.array((0.3, 1.0, 0.5)), dtype=np.float64
        )
        self._partially_observable = False
        self._target_pos = np.array([0, 0.85, 0.15])

    @property
    def model_name(self):
        return self._xml

    def set_task(self, task):
        self._task = task
        self._set_task_called = True
        self.__dict__.pop("sawyer_observation_space", None)

    def _free(self, jname, pos):
        j = self.model.joint(jname)
        qa, da = int(self.model.jnt_qposadr[j.id]), int(self.model.jnt_dofadr[j.id])
        qpos, qvel = self.data.qpos.copy(), self.data.qvel.copy()
        qpos[qa : qa + 3] = pos
        qpos[qa + 3 : qa + 7] = [1, 0, 0, 0]
        qvel[da : da + 6] = 0
        self.set_state(qpos, qvel)

    def reset_model(self):
        t = self._task
        self._reset_hand()
        self._target_pos = np.array(t["goal"], float)
        self._free("objjoint", t["obj"])
        if "base" in t:
            self._free("towerjoint", t["base"])
        if "bin" in t:
            self.model.body("bin").pos[:2] = t["bin"]
        for k, d in enumerate(t.get("clutter", [])):
            self._free(f"d{k + 1}joint", d)
        self.model.site("goal").pos = self._target_pos
        self.init_tcp = self.tcp_center
        self.init_left_pad = self.get_body_com("leftpad")
        self.init_right_pad = self.get_body_com("rightpad")
        self.obj_init_pos = np.array(t["obj"], float)
        return self._get_obs()

    @property
    def _target_site_config(self):
        return [("goal", self._target_pos)]

    def _get_id_main_object(self):
        return self.data.geom("objGeom").id

    def _get_pos_objects(self):
        p = [self.get_body_com("obj")]
        if self.cx_name.startswith("cx-stack2"):
            p.append(self.get_body_com("tower"))
        return np.concatenate(p)

    def _get_quat_objects(self):
        q = [
            Rotation.from_matrix(self.data.geom("objGeom").xmat.reshape(3, 3)).as_quat()
        ]
        if self.cx_name.startswith("cx-stack2"):
            q.append(
                np.zeros(4)
                if self.cx_name.endswith("-pos")
                else Rotation.from_matrix(
                    self.data.geom("towerGeom").xmat.reshape(3, 3)
                ).as_quat()
            )
        return np.concatenate(q)

    def success(self):
        o = self.get_body_com("obj")
        g = self._target_pos
        if self.cx_name.startswith("cx-pick-"):
            return float(np.linalg.norm(o - g) <= 0.06)
        if self.cx_name.startswith("cx-place-bin"):
            b = np.array(self._task["bin"])
            return float(np.linalg.norm(o[:2] - b) < 0.05 and o[2] < 0.045)
        b = self.get_body_com("tower")
        return float(
            np.linalg.norm(o[:2] - b[:2]) < 0.02 and abs(o[2] - (b[2] + 0.04)) < 0.01
        )

    def evaluate_state(self, obs, action):
        return 0.0, dict(
            success=self.success(),
            near_object=0.0,
            grasp_success=0.0,
            grasp_reward=0.0,
            in_place_reward=0.0,
            obj_to_target=0.0,
            unscaled_reward=0.0,
        )
