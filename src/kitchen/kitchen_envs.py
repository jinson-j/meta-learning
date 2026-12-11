"""KITCHEN: one fully built scene (counter, open-top drawer behind a lid, shelf, stove knob, mug, plate) on Meta-World's Sawyer arm + 39-d observation / 4-d action interface."""

import os, zlib, numpy as np
from scipy.spatial.transform import Rotation
from gymnasium.spaces import Box
from metaworld.sawyer_xyz_env import SawyerXYZEnv

HERE = os.path.dirname(os.path.abspath(__file__))
AST = os.path.join(HERE, "assets", "sawyer_xyz")
T = 200
exec(open(os.path.join(HERE, "asset_links.py")).read())
ensure(HERE)
HEAD = (
    '<mujoco>\n<include file="../scene/basic_scene.xml"/>\n<include file="../objects/assets/coffeemachine_dependencies.xml"/>\n<include file="../objects/assets/block_dependencies.xml"/>\n'
    '<include file="../objects/assets/xyz_base_dependencies.xml"/>\n<worldbody>\n<include file="../objects/assets/xyz_base.xml"/>\n'
)
TAIL = (
    '<site name="goal" pos="0.1 0.8 0.2" size="0.02" rgba="0 0 0.8 1"/>\n</worldbody>\n<actuator>\n<position ctrllimited="true" ctrlrange="-1 1" joint="r_close" kp="400" user="1"/>\n'
    '<position ctrllimited="true" ctrlrange="-1 1" joint="l_close" kp="400" user="1"/>\n</actuator>\n<equality>\n<weld body1="mocap" body2="hand" solref="0.02 1"></weld>\n</equality>\n</mujoco>\n'
)
COL = 'contype="1" conaffinity="1" friction="1 0.1 0.002" solimp="0.99 0.99 0.01" solref="0.01 1"'


def box(p, s, rgba, extra=""):
    return f'<geom type="box" pos="{p}" size="{s}" rgba="{rgba}" {COL} {extra}/>'


DRAWER_Y, SLIDE = 0.92, 0.16
SHELF = np.array([-0.20, 0.80])
SHELF_TOP = 0.12
KNOB = np.array([0.20, 0.84])
BAR = 0.07


def kitchen_xml():
    x = HEAD

    x += f'<body name="tray" pos="0 {DRAWER_Y} 0"><joint name="trayslide" type="slide" axis="0 1 0" range="{-SLIDE} 0" damping="4" armature="0.01"/><inertial pos="0 0 .04" mass=".3" diaginertia="2e-3 2e-3 2e-3"/>'
    x += (
        box("0 0 .03", ".09 .085 .005", ".75 .72 .6 1")
        + box(".088 0 .05", ".004 .085 .025", ".75 .72 .6 1")
        + box("-.088 0 .05", ".004 .085 .025", ".75 .72 .6 1")
    )
    x += box("0 .083 .05", ".09 .004 .025", ".75 .72 .6 1") + box(
        "0 -.083 .05", ".09 .004 .025", ".75 .72 .6 1"
    )
    x += (
        '<geom type="capsule" fromto="-.04 -.083 .05 -.04 -.12 .05" size=".008" rgba=".2 .2 .2 1" '
        + COL
        + '/><geom type="capsule" fromto=".04 -.083 .05 .04 -.12 .05" size=".008" rgba=".2 .2 .2 1" '
        + COL
        + '/>'
    )
    x += (
        '<geom type="capsule" fromto="-.04 -.12 .05 .04 -.12 .05" size=".008" rgba=".2 .2 .2 1" '
        + COL
        + '/><body name="handle" pos="0 -.12 .05"/></body>\n'
    )
    x += (
        '<body name="cabinet" pos="0 %.3f 0">' % DRAWER_Y
        + box("0 0 .105", ".11 .10 .004", ".55 .4 .3 1")
        + "".join(
            box(f"{sx*.105} {sy*.095} .05", ".006 .006 .05", ".55 .4 .3 1")
            for sx in (-1, 1)
            for sy in (-1, 1)
        )
    )
    x += box("0 .1 .05", ".11 .004 .05", ".55 .4 .3 1") + '</body>\n'

    x += (
        f'<body name="shelf" pos="{SHELF[0]} {SHELF[1]} 0">'
        + box(f"0 0 {SHELF_TOP/2}", ".07 .07 %.3f" % (SHELF_TOP / 2), ".6 .5 .35 1")
        + '</body>\n'
    )

    x += (
        f'<body name="knobpost" pos="{KNOB[0]} {KNOB[1]} 0">'
        + '<geom type="cylinder" pos="0 0 .02" size=".012 .02" rgba=".3 .3 .3 1" '
        + COL
        + '/>'
    )
    x += (
        f'<body name="knobbar" pos="0 0 .045"><joint name="knobhinge" type="hinge" axis="0 0 1" range="-0.2 2.2" damping="0.3" armature="0.001"/><inertial pos="{BAR/2} 0 0" mass=".03" diaginertia="1e-5 1e-4 1e-4"/>'
        + f'<geom type="box" pos="{BAR/2} 0 0" size="{BAR/2} .008 .008" rgba=".9 .3 .2 1" {COL} mass=".02"/>'
    )
    x += f'<body name="knobtip" pos="{BAR} 0 0"><inertial pos="0 0 0" mass=".01" diaginertia="1e-6 1e-6 1e-6"/><geom type="sphere" size=".012" rgba="1 .6 0 1" {COL} mass=".01"/></body></body></body>\n'

    x += '<body name="mugb" pos="0 0.6 0.001"><joint name="mugjoint" type="free" limited="false" damping="0." armature="0."/><inertial pos="0 0 .03" mass=".2" diaginertia="2e-4 2e-4 2e-4"/><include file="../objects/assets/mug.xml"/></body>\n'
    x += (
        '<body name="plateb" pos="0.1 0.7 0.012"><joint name="platejoint" type="free" limited="false" damping="0." armature="0."/><inertial pos="0 0 0" mass="'
        + ("0.75" if "mass" in os.environ.get("KT_VAR", "") else ".3")
        + '" diaginertia="8e-4 8e-4 8e-4"/>'
        + box(
            "0 0 0",
            ".035 .025 .012",
            ".9 .9 .95 1",
            'condim="4"' if "condim" in os.environ.get("KT_VAR", "") else "",
        )
        + '</body>\n'
    )
    return x + TAIL


TASKS = [
    "kt-drawer-open",
    "kt-drawer-close",
    "kt-mug-shelf",
    "kt-mug-drawer",
    "kt-open-and-stow",
    "kt-knob-turn",
    "kt-mug-plate",
    "kt-plate-shelf",
]

SLOTS = {
    "kt-drawer-open": ("handle", None),
    "kt-drawer-close": ("handle", None),
    "kt-mug-shelf": ("mugb", "shelf"),
    "kt-mug-drawer": ("mugb", "tray"),
    "kt-open-and-stow": ("mugb", "tray"),
    "kt-knob-turn": ("knobtip", None),
    "kt-mug-plate": ("mugb", "plateb"),
    "kt-plate-shelf": ("plateb", "shelf"),
}


def make_tasks(name, n=50):
    rng = np.random.default_rng(zlib.crc32(("KT" + name).encode()) % (1 << 30))
    out = []
    for i in range(n):
        d = dict(
            i=i,
            mug=np.array([rng.uniform(-0.08, 0.08), rng.uniform(0.58, 0.66), 0.001]),
            plate=np.array([rng.uniform(0.06, 0.12), rng.uniform(0.66, 0.72), 0.012]),
            slide=0.0,
            knob=0.0,
        )
        if name == "kt-drawer-close":
            d["slide"] = -rng.uniform(0.10, 0.16)
        if name in ("kt-mug-drawer",):
            d["slide"] = -SLIDE
        if name == "kt-mug-plate":
            d["mug"][0] = rng.uniform(-0.1, -0.02)
        if name in ("kt-mug-drawer", "kt-open-and-stow"):
            d["mug"][0] = rng.choice([-1, 1]) * rng.uniform(0.09, 0.13)
            d["mug"][1] = rng.uniform(0.58, 0.66)
        out.append(d)
    return out


class KtEnv(SawyerXYZEnv):
    def __init__(self, name):
        self.cx_name = name
        path = os.path.join(AST, "kitchen%s.xml" % os.environ.get("KT_VAR", ""))
        open(path, "w").write(kitchen_xml())
        self._xml = path
        self._task = None
        self.s1, self.s2 = SLOTS[name]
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
        self.s1, self.s2 = SLOTS[name]

    @property
    def model_name(self):
        return self._xml

    def set_task(self, task):
        self._task = task
        self._set_task_called = True
        self.__dict__.pop("sawyer_observation_space", None)

    def _setq(self, jname, vals):
        j = self.model.joint(jname)
        qa, da = int(self.model.jnt_qposadr[j.id]), int(self.model.jnt_dofadr[j.id])
        qpos, qvel = self.data.qpos.copy(), self.data.qvel.copy()
        v = np.atleast_1d(vals)
        qpos[qa : qa + len(v)] = v
        if len(v) == 3:
            qpos[qa + 3 : qa + 7] = [1, 0, 0, 0]
        qvel[da : da + (6 if len(v) == 3 else 1)] = 0
        self.set_state(qpos, qvel)

    def goal_for(self, nm):
        if nm == "kt-drawer-open":
            return np.array([0, DRAWER_Y - 0.12 - SLIDE, 0.05])
        if nm == "kt-drawer-close":
            return np.array([0, DRAWER_Y - 0.12, 0.05])
        if nm in ("kt-mug-shelf", "kt-plate-shelf"):
            return np.array([SHELF[0], SHELF[1], SHELF_TOP + 0.03])
        if nm in ("kt-mug-drawer", "kt-open-and-stow"):
            return np.array([0, DRAWER_Y - SLIDE, 0.06])
        if nm == "kt-knob-turn":
            return np.array(
                [KNOB[0] + BAR * np.cos(1.3), KNOB[1] + BAR * np.sin(1.3), 0.045]
            )
        return np.array([self._task["plate"][0], self._task["plate"][1], 0.045])

    def reset_model(self):
        t = self._task
        self._reset_hand()
        self._setq("mugjoint", t["mug"])
        self._setq("platejoint", t["plate"])
        self._setq("trayslide", t["slide"])
        self._setq("knobhinge", t["knob"])
        self._target_pos = self.goal_for(self.cx_name)
        self.model.site("goal").pos = self._target_pos
        self.init_tcp = self.tcp_center
        self.init_left_pad = self.get_body_com("leftpad")
        self.init_right_pad = self.get_body_com("rightpad")
        self.obj_init_pos = self.get_body_com(self.s1).copy()
        if self.cx_name == "kt-mug-plate":
            self._target_pos = np.array([t["plate"][0], t["plate"][1], 0.045])
            self.model.site("goal").pos = self._target_pos
        return self._get_obs()

    @property
    def _target_site_config(self):
        return [("goal", self._target_pos)]

    def _get_id_main_object(self):
        return self.data.geom("mug").id

    def _pos(self, nm):
        return self.get_body_com(nm).copy()

    def _get_pos_objects(self):
        return self._pos(self.s1)

    def _get_quat_objects(self):
        return Rotation.from_matrix(
            self.data.body(self.s1).xmat.reshape(3, 3)
        ).as_quat()

    def slide(self):
        return float(self.data.joint("trayslide").qpos[0])

    def success(self):
        n = self.cx_name
        mug = self._pos("mugb")
        sl = self.slide()
        inside = (
            abs(mug[0]) < 0.07
            and abs(mug[1] - (DRAWER_Y + sl)) < 0.07
            and mug[2] < 0.07
        )
        if n == "kt-drawer-open":
            return float(sl < -0.13)
        if n == "kt-drawer-close":
            return float(sl > -0.035)
        if n == "kt-mug-shelf":
            return float(
                np.linalg.norm(mug[:2] - SHELF) < 0.06 and mug[2] > SHELF_TOP - 0.01
            )
        if n in ("kt-mug-drawer", "kt-open-and-stow"):
            return float(inside and sl < -0.08)
        if n == "kt-knob-turn":
            return float(self.data.joint("knobhinge").qpos[0] > 1.0)
        pl = self._pos("plateb")
        if n == "kt-mug-plate":
            return float(
                np.linalg.norm(mug[:2] - pl[:2]) < 0.03
                and mug[2] > 0.015
                and pl[2] < 0.03
            )
        return float(np.linalg.norm(pl[:2] - SHELF) < 0.06 and pl[2] > SHELF_TOP - 0.01)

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
