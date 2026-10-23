"""Deterministic ACT-style primary policy, with an explicit CVAE ablation."""

import torch
from torch import nn

from language_regularisation.common.interfaces import Consumer

from .attention import DecoderLayer, EncoderLayer
from .vision import VisualCNN, spatial_position


class ACTConsumer(Consumer):
    def __init__(self, alphabet=4, slots=3, channel="discrete", horizon=20, layers=4, dropout=0.1):
        super().__init__()
        self.alphabet = alphabet
        self.slots = slots
        self.channel = channel
        self.horizon = horizon
        self.scene_cnn = VisualCNN()
        self.register_buffer("scene_position", spatial_position())
        self.symbols = nn.Parameter(torch.randn(alphabet, 256) * 0.02)
        self.slots_embedding = nn.Parameter(torch.randn(slots, 256) * 0.02)
        self.types = nn.Parameter(torch.randn(3, 256) * 0.02)
        self.state_projection = nn.Linear(7, 256)
        self.encoder = nn.ModuleList([EncoderLayer(dropout=dropout) for _ in range(layers)])
        self.decoder = nn.ModuleList([DecoderLayer(dropout=dropout) for _ in range(layers)])
        self.queries = nn.Parameter(torch.randn(horizon, 256) * 0.02)
        self.action_head = nn.Linear(256, 7)

    def encode(self, scene, state, program, extra=None):
        program.validate()
        if program.channel != self.channel:
            raise ValueError("Consumer channel differs from producer")
        if program.values.shape[1:] != (self.slots, self.alphabet):
            raise ValueError("Incorrect goal dimensions")
        if state.shape != (len(scene), 7):
            raise ValueError("State must contain six measured joints and opening")
        visual = (
            self.scene_cnn(scene).flatten(2).transpose(1, 2) + self.scene_position + self.types[0]
        )
        # Matrix multiplication preserves STE gradients. Only values and mask cross.
        goal = program.values @ self.symbols + self.slots_embedding + self.types[1]
        state_token = self.state_projection(state)[:, None] + self.types[2]
        memory = torch.cat((visual, goal, state_token), 1)
        padding = torch.cat(
            (
                torch.zeros(len(scene), 64, dtype=torch.bool, device=scene.device),
                ~program.mask,
                torch.zeros(len(scene), 1, dtype=torch.bool, device=scene.device),
            ),
            1,
        )
        if extra is not None:
            memory = torch.cat((memory, extra[:, None]), 1)
            padding = torch.cat(
                (padding, torch.zeros(len(scene), 1, dtype=torch.bool, device=scene.device)), 1
            )
        for layer in self.encoder:
            memory = layer(memory, padding)
        return memory, padding

    def decode(self, memory, padding):
        # Materialise query copies: a Parameter view retains requires_grad under
        # no_grad and breaks PyTorch's ModuleTracker during FLOP accounting.
        x = self.queries[None].repeat(len(memory), 1, 1)
        for layer in self.decoder:
            x = layer(x, memory, padding)
        return self.action_head(x)

    def forward(self, scene, state, program):
        return self.decode(*self.encode(scene, state, program))


class CVAEACTConsumer(ACTConsumer):
    """Separate ablation: action-derived style during training, exact zero at inference."""

    def __init__(self, *args, latent_dim=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.latent_dim = latent_dim
        self.posterior_action = nn.Linear(7, 256)
        self.posterior_state = nn.Linear(7, 256)
        self.cls = nn.Parameter(torch.randn(1, 1, 256) * 0.02)
        self.posterior_position = nn.Parameter(torch.randn(1, self.horizon + 2, 256) * 0.02)
        self.posterior = nn.ModuleList([EncoderLayer() for _ in range(4)])
        self.posterior_stats = nn.Linear(256, latent_dim * 2)
        self.style = nn.Linear(latent_dim, 256)

    def forward_with_posterior(self, scene, state, program, actions, valid_mask):
        if not valid_mask.any(-1).all():
            raise ValueError("Each chunk needs a valid action")
        x = torch.cat(
            (
                self.cls.expand(len(scene), -1, -1),
                self.posterior_state(state)[:, None],
                self.posterior_action(actions),
            ),
            1,
        )
        padding = torch.cat(
            (torch.zeros(len(scene), 2, dtype=torch.bool, device=scene.device), ~valid_mask), 1
        )
        x = x + self.posterior_position
        for layer in self.posterior:
            x = layer(x, padding)
        mu, logvar = self.posterior_stats(x[:, 0]).chunk(2, -1)
        style = mu + torch.exp(logvar * 0.5) * torch.randn_like(mu)
        prediction = self.decode(*self.encode(scene, state, program, self.style(style)))
        return prediction, mu, logvar

    def forward(self, scene, state, program):
        zero = state.new_zeros(len(state), self.latent_dim)
        return self.decode(*self.encode(scene, state, program, self.style(zero)))


def masked_l1(prediction, actions, valid_mask):
    if (
        prediction.shape != actions.shape
        or valid_mask.shape != actions.shape[:2]
        or not valid_mask.any(-1).all()
    ):
        raise ValueError("Invalid action chunk/mask; empty chunks are forbidden")
    per_example = ((prediction - actions).abs() * valid_mask[..., None]).sum((1, 2)) / (
        7 * valid_mask.sum(1)
    )
    return per_example.mean()


def cvae_loss(prediction, actions, mask, mu, logvar, beta=10.0):
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
    return masked_l1(prediction, actions, mask) + beta * kl
