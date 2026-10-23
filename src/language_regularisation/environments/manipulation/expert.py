"""Privileged scripted expert. IK plans; bounded MuJoCo actuators execute."""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from language_regularisation.data.manipulation.episodes import DemonstrationEpisode


class GraspPlanningError(RuntimeError):
    pass


class ScriptedGraspExpert:
    def __init__(
        self, approach_steps=40, descend_steps=60, close_steps=20, lift_steps=60, hold_steps=20
    ):
        self.durations = (approach_steps, descend_steps, close_steps, lift_steps, hold_steps)

    def inverse_kinematics(self, world, position, yaw, initial=None, opening=None):
        scratch = mujoco.MjData(world.model)
        scratch.qpos[:] = world.data.qpos
        if opening is not None:
            scratch.qpos[6:8] = opening * 0.0475
        target = Rotation.from_euler("xyz", [np.pi, 0, yaw]).as_matrix()
        lo, hi = world.model.jnt_range[:6].T

        def residual(joints):
            scratch.qpos[:6] = joints
            mujoco.mj_forward(world.model, scratch)
            return np.r_[
                5 * (scratch.site_xpos[world.site_id] - position),
                Rotation.from_matrix(
                    scratch.site_xmat[world.site_id].reshape(3, 3) @ target.T
                ).as_rotvec(),
            ]

        initial = world.data.qpos[:6] if initial is None else initial
        result = least_squares(
            residual, np.clip(initial, lo + 1e-7, hi - 1e-7), bounds=(lo, hi), max_nfev=80
        )
        if np.linalg.norm(residual(result.x)) > 0.015:
            raise GraspPlanningError("No precise reachable downward grasp")
        violations = world.collision_violations(scratch)
        if violations:
            raise GraspPlanningError("IK collision: " + "; ".join(violations))
        return result.x

    def choose_yaw(self, world, position):
        # Search rotations using true settled pose, then choose a reachable narrow grasp.
        from language_regularisation.data.manipulation.categories import vertices

        category = world.scene.target
        if category.shape == 0:
            points = None
        else:
            points = (
                vertices(category.shape, world.config.diameters[category.size])
                @ world.data.xmat[world.target_id].reshape(3, 3).T
            )
        candidates = []
        for yaw in np.linspace(-np.pi, np.pi, 17)[:-1]:
            closing = np.array([np.sin(yaw), -np.cos(yaw), 0])
            width = (
                world.config.diameters[category.size]
                if points is None
                else np.ptp(points @ closing)
            )
            opening = min(1.0, (float(width) + 0.012) / 0.095)
            try:
                self.inverse_kinematics(world, position, yaw, opening=opening)
            except GraspPlanningError:
                continue
            candidates.append((float(width) + 0.0001 * abs(yaw + np.pi / 2), float(yaw), opening))
        if not candidates:
            raise GraspPlanningError("No reachable grasp orientation")
        return min(candidates, key=lambda p: p[0])[1:]

    def run(self, world, record=False, exemplar=None):
        if record and (not world.render_enabled or exemplar is None):
            raise ValueError(
                "Collecting episodes requires actual renders and an independent exemplar"
            )
        images = []
        states = []
        actions = []
        failure = None
        target = world.data.xpos[world.target_id].copy()
        grasp = np.r_[target[:2], max(0.003, float(target[2]) - 0.0088)]
        try:
            yaw, opening = self.choose_yaw(world, grasp)
            destinations = [
                (np.r_[target[:2], 0.22], opening),
                (grasp, opening),
                (grasp, 0.0),
                (np.r_[target[:2], 0.24], 0.0),
                (np.r_[target[:2], 0.24], 0.0),
            ]
            last_q = None
            previous_opening = float(world.state()[-1])
            for (destination, opening), steps in zip(destinations, self.durations):
                start = world.data.site_xpos[world.site_id].copy()
                start_open = previous_opening
                previous_opening = opening
                for i in range(steps):
                    fraction = (i + 1) / steps
                    position = start + (destination - start) * fraction
                    q = self.inverse_kinematics(world, position, yaw, initial=last_q)
                    last_q = q
                    command = np.r_[
                        q, np.clip(start_open + (opening - start_open) * fraction, 0, 1)
                    ].astype(np.float32)
                    if record:
                        obs = world.observe()
                        images.append(obs["scene"])
                        states.append(obs["state"])
                        actions.append(command)
                    _, status = world.step(command)
                    violations = world.collision_violations()
                    if violations:
                        raise GraspPlanningError("Physical collision: " + "; ".join(violations))
                    if status["terminated"]:
                        break
                if status["terminated"]:
                    break
        except GraspPlanningError as error:
            failure = str(error)
        status = world.evaluate_status()
        if failure is not None:
            status["success"] = False
        status.update(
            {
                "planning_failure": failure,
                "category": world.scene.target.tuple,
                "family_id": world.scene.family_id,
                "split": world.scene.split,
                "scene_spec": world.scene.to_dict(),
                "seed": world.scene.seed,
                "placement_rejections": world.scene.placement_rejections,
                "expert": "cartesian_waypoints_collision_checked_v3",
                "provenance": world.provenance(),
            }
        )
        status["grasp_failure_after_correct_selection"] = bool(
            world.selected_target and not status["success"]
        )
        if record and actions:
            status["episode"] = DemonstrationEpisode(
                np.asarray(exemplar),
                np.asarray(images),
                np.asarray(states),
                np.asarray(actions),
                {k: v for k, v in status.items() if k != "episode"},
            ).validate()
        return status

    def collect(self, world, exemplar):
        return self.run(world, record=True, exemplar=exemplar)
