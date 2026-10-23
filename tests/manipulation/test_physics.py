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
