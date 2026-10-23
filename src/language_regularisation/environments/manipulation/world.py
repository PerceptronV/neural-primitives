"""Actual MuJoCo contact dynamics with measured seven-dimensional observations."""

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from language_regularisation.data.manipulation.categories import DIAMETERS

from .assets import I2RT_COMMIT, robot_xml


@dataclass(frozen=True)
class PhysicsConfig:
    diameters: tuple = DIAMETERS
    physics_dt: float = 0.002
    friction_cone: str = "elliptic"
    friction_impratio: float = 10.0
    noslip_iterations: int = 10
    command_hz: int = 20
    pedestal_height: float = 0.30
    kp: tuple = (80.0, 80.0, 80.0, 10.0, 10.0, 10.0)
    kd: tuple = (5.0, 5.0, 5.0, 1.5, 1.5, 1.5)
    force_limits: tuple = (28.0, 28.0, 28.0, 10.0, 10.0, 10.0)
    gripper_kp: float = 1000.0
    gripper_kd: float = 20.0
    gripper_force: float = 10.0
    camera_position: tuple = (0.60, -0.45, 0.50)
    camera_target: tuple = (0.38, 0, 0.08)
    camera_fovy: float = 40.0
    lift_threshold: float = 0.08
    retention_steps: int = 20
    max_steps: int = 240

    def __post_init__(self):
        if (
            abs(
                round(1 / (self.command_hz * self.physics_dt)) * self.physics_dt
                - 1 / self.command_hz
            )
            > 1e-10
        ):
            raise ValueError("Physics timestep must divide control interval")
        if len(self.diameters) != 4 or min(self.diameters) <= 0:
            raise ValueError("Need four positive diameters")


class YAMEnvironment:
    def __init__(self, scene, config=None, render=True):
        self.scene = scene.validate()
        self.config = config or PhysicsConfig()
        self.render_enabled = render
        self.model = mujoco.MjModel.from_xml_string(robot_xml(scene, self.config))
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self.steps = 0
        self.retained = 0
        self.max_target_height = 0.0
        self.wrong_pickup = False
        self.selected_target = False
        self.selection = None
        self.contact_streaks = {}
        self.site_id = self.model.site("grasp_site").id
        self.target_id = self.model.body(f"object_{scene.target_index}").id
        self.object_ids = [self.model.body(f"object_{i}").id for i in range(len(scene.objects))]
        self.pad_ids = [self.model.geom(name + "_pad").id for name in ("tip_left", "tip_right")]
        self.data.qpos[:6] = [0, 2.166713, 1.250908, -0.654994, 0, -1.570798]
        self.data.qpos[6:8] = 0.0475
        mujoco.mj_forward(self.model, self.data)
        # Initial placement is allowed only at reset. Thereafter all motion is dynamics.
        rest = np.r_[self.data.qpos[:6], 1.0]
        for _ in range(20):
            self._integrate(rest)
        self.initial_heights = {i: float(self.data.xpos[i, 2]) for i in self.object_ids}
        self.steps = 0
        self.retained = 0

    def state(self):
        return np.r_[self.data.qpos[:6], self.data.qpos[6:8].mean() / 0.0475].astype(np.float32)

    def observe(self):
        scene = self.render() if self.render_enabled else None
        return {"scene": scene, "state": self.state()}

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=128, width=128)
        self.renderer.update_scene(self.data, camera="scene")
        return self.renderer.render().copy()

    def _integrate(self, action):
        for _ in range(round(1 / (self.config.command_hz * self.config.physics_dt))):
            # Position actuators implement implicit damping. Bias feed-forward is
            # represented as a reference offset so total actuator force stays capped.
            self.data.ctrl[:6] = action[:6] + self.data.qfrc_bias[:6] / np.asarray(self.config.kp)
            self.data.ctrl[6] = action[6] * 0.0475
            mujoco.mj_step(self.model, self.data)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected seven finite physical commands")
        bounded = np.clip(
            action, np.r_[self.model.jnt_range[:6, 0], 0], np.r_[self.model.jnt_range[:6, 1], 1]
        )
        self._integrate(bounded)
        self.steps += 1
        contacts = self.contact_objects()
        for body, touched in contacts.items():
            self.contact_streaks[body] = (
                self.contact_streaks.get(body, 0) + 1 if len(touched) == 2 else 0
            )
        if self.selection is None:
            selected = [body for body, streak in self.contact_streaks.items() if streak >= 3]
            if len(selected) == 1:
                self.selection = selected[0]
            elif len(selected) > 1:
                self.selection = -1
        self.selected_target = self.selection == self.target_id
        status = self.evaluate_status()
        self.max_target_height = max(self.max_target_height, status["target_height"])
        self.retained = (
            self.retained + 1 if status["target_lifted"] and status["bilateral_contact"] else 0
        )
        self.wrong_pickup = self.wrong_pickup or status["wrong_object_pickup"]
        return self.observe(), self.evaluate_status()

    def collision_violations(self, data=None):
        """Reject robot/table and robot/distractor contact; target-pad contact is allowed."""
        data = self.data if data is None else data
        violations = []
        fixed_base = self.model.body("base").id
        for contact in data.contact:
            if contact.dist >= -0.0005:
                continue
            a, b = map(int, contact.geom)
            ba, bb = map(int, self.model.geom_bodyid[[a, b]])
            for robot_geom, robot_body, other_body in ((a, ba, bb), (b, bb, ba)):
                if robot_body in {0, fixed_base, *self.object_ids}:
                    continue
                if other_body in self.object_ids:
                    if other_body == self.target_id and robot_geom in self.pad_ids:
                        continue
                    violations.append(
                        f"robot/object contact: {self.model.body(robot_body).name}/{self.model.body(other_body).name}"
                    )
                elif other_body == 0:
                    violations.append(f"robot/table contact: {self.model.body(robot_body).name}")
        return sorted(set(violations))

    def contact_objects(self):
        contacts = {i: set() for i in self.object_ids}
        for c in self.data.contact:
            a, b = map(int, c.geom)
            for pad, other in ((a, b), (b, a)):
                if pad in self.pad_ids:
                    body = int(self.model.geom_bodyid[other])
                    if body in contacts:
                        contacts[body].add(pad)
        return contacts

    def evaluate_status(self):
        contact = self.contact_objects()
        height = float(self.data.xpos[self.target_id, 2])
        target_lifted = height - self.initial_heights[self.target_id] >= self.config.lift_threshold
        wrong = any(
            float(self.data.xpos[i, 2]) - self.initial_heights[i] >= self.config.lift_threshold
            for i in self.object_ids
            if i != self.target_id
        )
        return {
            "success": self.retained >= self.config.retention_steps
            and not (wrong or self.wrong_pickup),
            "target_lifted": bool(target_lifted),
            "bilateral_contact": len(contact[self.target_id]) == 2,
            "correct_selection": self.selected_target,
            "selection_criterion": "first object with bilateral pad contact for 3 control steps",
            "target_height": height,
            "wrong_object_pickup": bool(wrong or self.wrong_pickup),
            "steps": self.steps,
            "max_target_height": self.max_target_height,
            "terminated": self.steps >= self.config.max_steps,
        }

    def provenance(self):
        return {
            "i2rt_commit": I2RT_COMMIT,
            "mujoco_version": mujoco.__version__,
            "physics": asdict(self.config),
            "finger_collision": "official distal facet boxes",
            "control": "bounded implicit PD with bias compensation",
        }

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
