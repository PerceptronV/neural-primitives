"""Independent visual evidence encoder and permutation-equivariant candidate scorer."""

import torch
from torch import nn
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program, straight_through
from language_regularisation.training.core import TaskAdapter


class Vision(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, width),
            nn.ReLU(),
        )

    def forward(self, rgb):
        # Fixed full-frame downsampling preserves physical size; no object crop.
        rgb = F.avg_pool2d(rgb.float() / 255, 2)
        return self.net(rgb * 2 - 1)


class SelectionProducer(nn.Module):
    def __init__(self, condition="learned", slots=3, alphabet=4, estimator="softmax"):
        super().__init__()
        if condition not in {"learned", "continuous", "direct", "oracle"}:
            raise ValueError("Unknown selection condition")
        if estimator not in {"softmax", "identity"}:
            raise ValueError("Unknown selection gradient estimator")
        if condition != "learned" and estimator != "softmax":
            raise ValueError("Identity estimator requires the learned discrete condition")
        # Opt-in training noise is configured by the dedicated development runner.
        # It is absent from inference and from all historical/default recipes.
        self.exploration_scale = 0.0
        self.exploration_generator = None
        self.estimator = estimator
        self.condition, self.slots, self.alphabet = condition, slots, alphabet
        if condition != "oracle":
            self.vision = Vision()
            self.head = nn.Linear(64, 64 if condition == "direct" else slots * alphabet)

    def forward(self, evidence):
        if self.condition == "oracle":
            if evidence.ndim != 2 or evidence.shape[1] != 3:
                raise ValueError("Oracle requires three factors")
            values = F.one_hot(evidence, 4).float()
        else:
            features = self.head(self.vision(evidence))
            if self.condition == "direct":
                values = features[:, None]
            else:
                logits = features.reshape(-1, self.slots, self.alphabet)
                if self.condition != "learned":
                    values = logits
                elif self.estimator == "identity":
                    hard = F.one_hot(logits.argmax(-1), self.alphabet).to(logits)
                    # Parentheses preserve exact hard values even for large finite scores.
                    # The derivative is identity; this is not normalised VQ or sampling.
                    values = hard + (logits - logits.detach())
                else:
                    if self.training and self.exploration_scale > 0:
                        if self.exploration_generator is None:
                            raise RuntimeError("Exploration requires an explicit isolated RNG")
                        uniform = torch.rand(
                            logits.shape,
                            device=logits.device,
                            dtype=logits.dtype,
                            generator=self.exploration_generator,
                        ).clamp(torch.finfo(logits.dtype).eps, 1 - torch.finfo(logits.dtype).eps)
                        logits = logits + self.exploration_scale * (-uniform.log()).log().neg()
                    values = straight_through(logits)
        channel = "discrete" if self.condition in {"learned", "oracle"} else "continuous"
        return Program(
            values, torch.ones(values.shape[:2], dtype=torch.bool, device=values.device), channel
        )


class SelectionConsumer(nn.Module):
    def __init__(self, condition="learned", slots=3, alphabet=4):
        super().__init__()
        self.vision = Vision()
        self.goal = nn.Sequential(
            nn.Linear(64 if condition == "direct" else slots * alphabet, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
        )
        self.score = nn.Sequential(nn.Linear(64 * 3, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, candidates, program):
        b, n = candidates.shape[:2]
        visual = self.vision(candidates.flatten(0, 1)).reshape(b, n, 64)
        code = (program.values * program.mask[..., None]).flatten(1)
        goal = self.goal(code)[:, None].expand(-1, n, -1)
        return self.score(torch.cat((visual, goal, visual * goal), -1)).squeeze(-1)


class SelectionAdapter(TaskAdapter):
    def __init__(self, condition="learned", transform=None):
        self.condition, self.transform = condition, transform

    def produce(self, producer, batch):
        program = producer(batch["factors"] if self.condition == "oracle" else batch["goal"])
        return self.transform(program) if self.transform else program

    def predict(self, consumer, batch, program):
        return consumer(batch["candidates"], program)

    def loss(self, prediction, batch):
        return F.cross_entropy(prediction, batch["target"])

    def exact_matches(self, prediction, batch):
        return prediction.argmax(-1) == batch["target"]

    def metrics(self, prediction, batch):
        return {
            "exact_accuracy": float(self.exact_matches(prediction, batch).float().mean()),
            "loss": float(self.loss(prediction, batch)),
        }
