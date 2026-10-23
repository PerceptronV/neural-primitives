"""Episode-safe action chunks and normalisation fitted exclusively to training."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class DemonstrationEpisode:
    exemplar: np.ndarray
    scenes: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    metadata: dict

    def validate(self):
        n = len(self.actions)
        if n == 0 or self.actions.shape != (n, 7) or self.states.shape != (n, 7):
            raise ValueError("Nonempty T x 7 states and commands required")
        if self.scenes.shape != (n, 128, 128, 3) or self.exemplar.shape != (128, 128, 3):
            raise ValueError("Expected full-frame RGB128 scenes and exemplar")
        if not np.isfinite(self.actions).all() or not np.isfinite(self.states).all():
            raise ValueError("Non-finite episode")
        if not {"family_id", "split", "success"} <= self.metadata.keys():
            raise ValueError("Episode provenance is incomplete")
        if "scene_spec" in self.metadata:
            from .scenes import SceneSpec

            scene = SceneSpec.from_dict(self.metadata["scene_spec"])
            if (
                scene.split != self.metadata["split"]
                or scene.family_id != self.metadata["family_id"]
            ):
                raise ValueError("Scene metadata differs from episode provenance")
        return self

    def save(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            exemplar=self.exemplar,
            scenes=self.scenes,
            states=self.states,
            actions=self.actions,
            metadata=np.array(json.dumps(self.metadata)),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            return cls(
                d["exemplar"],
                d["scenes"],
                d["states"],
                d["actions"],
                json.loads(str(d["metadata"])),
            ).validate()


@dataclass
class Normalisation:
    action_mean: np.ndarray
    action_std: np.ndarray
    state_mean: np.ndarray
    state_std: np.ndarray
    training_families: tuple[str, ...]

    def to_dict(self):
        return {
            k: v.tolist() if isinstance(v, np.ndarray) else list(v) for k, v in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, value):
        return cls(
            *(
                np.array(value[k], dtype=np.float32)
                for k in ("action_mean", "action_std", "state_mean", "state_std")
            ),
            tuple(value["training_families"]),
        )

    def denormalise_actions(self, actions):
        return np.asarray(actions) * self.action_std + self.action_mean

    def normalise_state(self, state):
        return (np.asarray(state) - self.state_mean) / self.state_std


def fit_normalisation(episodes, minimum_std=0.01):
    episodes = list(episodes)
    if not episodes or any(e.metadata["split"] != "train" for e in episodes):
        raise ValueError("Fit normalisation on nonempty training episodes only")
    for e in episodes:
        e.validate()
    actions = np.concatenate([e.actions for e in episodes])
    states = np.concatenate([e.states for e in episodes])
    return Normalisation(
        actions.mean(0),
        np.maximum(actions.std(0), minimum_std),
        states.mean(0),
        np.maximum(states.std(0), minimum_std),
        tuple(sorted({e.metadata["family_id"] for e in episodes})),
    )


class ManipulationDataset(Dataset):
    def __init__(self, episodes, horizon=20, normalisation=None, include_failed=False):
        self.episodes = [e.validate() for e in episodes]
        if not self.episodes or horizon < 1:
            raise ValueError("Need episodes and positive horizon")
        if not include_failed and any(not e.metadata["success"] for e in self.episodes):
            raise ValueError(
                "Failed demonstrations must be retained in ledger, not silently used as successful BC targets"
            )
        splits = {e.metadata["split"] for e in self.episodes}
        if len(splits) != 1:
            raise ValueError("Each dataset contains exactly one split")
        self.normalisation = normalisation or fit_normalisation(self.episodes)
        if splits != {"train"} and set(self.normalisation.training_families) & {
            e.metadata["family_id"] for e in self.episodes
        }:
            raise ValueError("Scene family leaked across training and evaluation")
        self.horizon = horizon
        self.index = [(i, t) for i, e in enumerate(self.episodes) for t in range(len(e.actions))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        i, t = self.index[index]
        e = self.episodes[i]
        n = min(self.horizon, len(e.actions) - t)
        action = np.zeros((self.horizon, 7), dtype=np.float32)
        action[:n] = (
            e.actions[t : t + n] - self.normalisation.action_mean
        ) / self.normalisation.action_std
        mask = torch.arange(self.horizon) < n

        def rgb(image):
            return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255

        return {
            "exemplar": rgb(e.exemplar),
            "scene": rgb(e.scenes[t]),
            "state": torch.as_tensor(
                self.normalisation.normalise_state(e.states[t]), dtype=torch.float32
            ),
            "actions": torch.from_numpy(action),
            "valid_mask": mask,
        }
