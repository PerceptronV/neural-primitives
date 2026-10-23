"""Replay saved physical commands from declared reset state, without policy/expert help."""

import numpy as np

from language_regularisation.data.manipulation.episodes import DemonstrationEpisode
from language_regularisation.data.manipulation.scenes import SceneSpec
from language_regularisation.environments.manipulation import PhysicsConfig, YAMEnvironment


def replay_episode(path, render=True, state_atol=1e-5, pixel_atol=0):
    episode = DemonstrationEpisode.load(path)
    if "scene_spec" not in episode.metadata:
        raise ValueError("Episode predates replayable scene declarations")
    scene = SceneSpec.from_dict(episode.metadata["scene_spec"])
    config = PhysicsConfig(**episode.metadata["provenance"]["physics"])
    state_error = 0.0
    pixel_error = 0
    with YAMEnvironment(scene, config, render=render) as world:
        for image, state, command in zip(episode.scenes, episode.states, episode.actions):
            observed = world.observe()
            state_error = max(state_error, float(np.abs(observed["state"] - state).max()))
            if render:
                pixel_error = max(
                    pixel_error,
                    int(np.abs(observed["scene"].astype(int) - image.astype(int)).max()),
                )
            world.step(command)
        status = world.evaluate_status()
    return {
        "state_match": state_error <= state_atol,
        "pixels_checked": render,
        "pixel_match": pixel_error <= pixel_atol if render else None,
        "max_state_error": state_error,
        "max_pixel_error": pixel_error if render else None,
        "physical_success": status["success"],
        "recorded_success": episode.metadata["success"],
        "steps": len(episode.actions),
    }
