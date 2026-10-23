import numpy as np
import pytest

from language_regularisation.data.manipulation.categories import Category
from language_regularisation.data.manipulation.scenes import ObjectSpec, SceneSpec
from language_regularisation.environments.manipulation import (
    ScriptedGraspExpert,
    YAMEnvironment,
)


def scene():
    cat = Category(0, 0, 2)
    return SceneSpec(
        (ObjectSpec(cat, (0.36, 0, 0.02), (1, 0, 0, 0)),), cat, "train", "physics-check", 0
    )


def test_commands_use_dynamics_and_measured_state():
    with YAMEnvironment(scene(), render=False) as world:
        before = world.data.qpos.copy()
        command = world.state().copy()
        command[0] += 0.2
        world.step(command)
        assert not np.isclose(world.data.qpos[0], command[0])
        assert not np.array_equal(world.data.qpos, before)
        assert world.data.time >= 0.05
        world.data.qpos[6] = 0.01
        world.data.qpos[7] = 0.02
        assert np.isclose(world.state()[-1], 0.015 / 0.0475)
        with pytest.raises(ValueError):
            world.step(np.zeros(14))


def test_physical_cube_expert_lifts_and_retains_without_constraints():
    with YAMEnvironment(scene(), render=False) as world:
        result = ScriptedGraspExpert().run(world, record=False)
        assert result["success"], result
        assert result["max_target_height"] > 0.08
        assert world.model.neq == 1  # gripper coupling only, no object weld


def test_selection_requires_persistent_bilateral_contact(monkeypatch):
    with YAMEnvironment(scene(), render=False) as world:
        touched = {world.target_id: {world.pad_ids[0]}}
        monkeypatch.setattr(world, "contact_objects", lambda: touched)
        command = world.state().copy()
        for _ in range(4):
            world.step(command)
        assert not world.selected_target
        touched[world.target_id] = set(world.pad_ids)
        world.step(command)
        world.step(command)
        assert not world.selected_target
        world.step(command)
        assert world.selected_target and world.evaluate_status()["correct_selection"]


def test_expert_handles_reachable_cube_with_rotated_grasp():
    from language_regularisation.data.manipulation import sample_scene

    # Regression: v3 accepted the endpoint then demanded an abrupt 45-degree
    # wrist rotation at the first approach waypoint, failing before any motion.
    specification = sample_scene(922200, target=Category(0, 2, 2), count=2)
    with YAMEnvironment(specification, render=False) as world:
        result = ScriptedGraspExpert().run(world)
        assert result["success"], result
        assert result["correct_selection"]
        assert not result["wrong_object_pickup"]
        assert world.retained >= world.config.retention_steps
        assert not world.collision_violations()


def test_grasp_search_checks_path_and_preserves_live_dynamics(monkeypatch):
    from language_regularisation.environments.manipulation import GraspPlanningError

    expert = ScriptedGraspExpert()
    with YAMEnvironment(scene(), render=False) as world:
        qpos, qvel, ctrl, time = (
            world.data.qpos.copy(),
            world.data.qvel.copy(),
            world.data.ctrl.copy(),
            world.data.time,
        )
        target = world.data.xpos[world.target_id].copy()
        grasp = np.r_[target[:2], max(0.003, target[2] - 0.0088)]
        check = expert.check_approach
        attempted = []

        def reject_first_path(world, position, yaw, opening):
            attempted.append(yaw)
            if len(attempted) == 1:
                raise GraspPlanningError("deliberate approach obstruction")
            return check(world, position, yaw, opening)

        monkeypatch.setattr(expert, "check_approach", reject_first_path)
        chosen, _ = expert.choose_yaw(world, grasp)
        assert len(attempted) >= 2 and chosen != attempted[0]
        assert any(
            r["failure"] == "deliberate approach obstruction" for r in expert.planning_attempts
        )
        np.testing.assert_array_equal(world.data.qpos, qpos)
        np.testing.assert_array_equal(world.data.qvel, qvel)
        np.testing.assert_array_equal(world.data.ctrl, ctrl)
        assert world.data.time == time and world.steps == 0


def test_no_feasible_approach_keeps_scene_as_failed_attempt(monkeypatch):
    from language_regularisation.environments.manipulation import GraspPlanningError

    def obstruct(*args, **kwargs):
        raise GraspPlanningError("deliberate approach obstruction")

    expert = ScriptedGraspExpert()
    monkeypatch.setattr(expert, "check_approach", obstruct)
    with YAMEnvironment(scene(), render=False) as world:
        result = expert.run(world)
        assert not result["success"] and result["steps"] == 0
        assert len(result["planning_attempts"]) == 16
        assert all(r["failure"] for r in result["planning_attempts"])
        assert result["seed"] == world.scene.seed


def test_ik_rejects_collision_even_for_reachable_pose(monkeypatch):
    from language_regularisation.environments.manipulation import GraspPlanningError

    with YAMEnvironment(scene(), render=False) as world:
        monkeypatch.setattr(world, "collision_violations", lambda data=None: ["obstruction"])
        with pytest.raises(GraspPlanningError, match="IK collision"):
            ScriptedGraspExpert().inverse_kinematics(
                world,
                world.data.site_xpos[world.site_id].copy(),
                -np.pi / 2,
                orientation=world.data.site_xmat[world.site_id].reshape(3, 3).copy(),
            )
