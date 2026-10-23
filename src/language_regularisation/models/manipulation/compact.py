"""Declared compact goal-conditioned ACT/CVAE recipe inspired by policy-surprise.

Spatial scene tokens and independent exemplar weights preserve our multi-object
interface task. Physical inference never uses the training-only action posterior.
"""

import torch
from torch import nn

from language_regularisation.common.interfaces import Consumer, Producer, Program

from .vision import spatial_position


class CompactVision(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 24, 5, 2, 2),
            nn.ReLU(),
            nn.Conv2d(24, 48, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(48, 64, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )

    def forward(self, image):
        if image.shape[1:] != (3, 128, 128):
            raise ValueError("Compact policy still requires full-frame RGB128")
        return super().forward(image * 2 - 1)


class CompactDirectProducer(Producer):
    channel = "continuous"

    def __init__(self):
        super().__init__()
        self.cnn = CompactVision()
        self.register_buffer("position", spatial_position(64))

    def forward(self, exemplar):
        values = self.cnn(exemplar).flatten(2).transpose(1, 2) + self.position
        return Program(
            values,
            torch.ones(values.shape[:2], dtype=torch.bool, device=values.device),
            self.channel,
        )


class CompactExemplarProducer(Producer):
    def __init__(self, alphabet=4, slots=3, channel="discrete", temperature=1.0):
        super().__init__()
        from .producer import ExemplarProducer

        self.interface = ExemplarProducer(alphabet, slots, channel, temperature)
        # Preserve its declared code transform, with an independent compact CNN.
        self.interface.cnn = CompactVision()
        self.interface.head = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128), nn.GELU(), nn.Linear(128, alphabet * slots)
        )
        self.channel = channel

    def forward(self, exemplar):
        return self.interface(exemplar)


class CompactACTConsumer(Consumer):
    def __init__(
        self,
        alphabet=4,
        slots=3,
        channel="discrete",
        horizon=8,
        layers=2,
        width=128,
        heads=4,
        dropout=0.0,
        use_cvae=True,
        latent_dim=16,
    ):
        super().__init__()
        self.alphabet, self.slots, self.channel = alphabet, slots, channel
        self.horizon, self.use_cvae, self.latent_dim = horizon, use_cvae, latent_dim
        self.scene_cnn = CompactVision()
        self.visual_projection = nn.Linear(64, width)
        self.register_buffer("position", spatial_position(width))
        self.symbols = nn.Parameter(torch.randn(alphabet, width) * 0.02)
        self.slots_embedding = nn.Parameter(torch.randn(slots, width) * 0.02)
        self.types = nn.Parameter(torch.randn(4, width) * 0.02)
        self.state_projection = nn.Linear(7, width)
        self.queries = nn.Parameter(torch.randn(1, horizon, width) * 0.02)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(width, heads, width * 4, dropout=dropout, batch_first=True),
            layers,
        )
        self.action_head = nn.Linear(width, 7)
        if use_cvae:
            self.posterior_action = nn.Linear(7, width)
            self.posterior_cls = nn.Parameter(torch.zeros(1, 1, width))
            self.posterior_position = nn.Parameter(torch.randn(1, horizon + 2, width) * 0.02)
            self.posterior = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    width, heads, width * 4, dropout=dropout, batch_first=True
                ),
                layers,
                enable_nested_tensor=False,
            )
            self.posterior_stats = nn.Linear(width, latent_dim * 2)
            self.style = nn.Linear(latent_dim, width)

    def forward(self, scene, state, program, actions=None, valid_mask=None):
        program.validate()
        if program.channel != self.channel or program.values.shape[1:] != (
            self.slots,
            self.alphabet,
        ):
            raise ValueError("Goal interface differs from compact consumer")
        if state.shape != (len(scene), 7):
            raise ValueError("Expected six joints and measured opening")
        visual = self.visual_projection(self.scene_cnn(scene).flatten(2).transpose(1, 2))
        state_token = self.state_projection(state)
        goal = program.values @ self.symbols + self.slots_embedding + self.types[1]
        tokens = [
            visual + self.position + self.types[0],
            goal,
            state_token[:, None] + self.types[2],
        ]
        padding = [
            torch.zeros(len(scene), 64, dtype=torch.bool, device=scene.device),
            ~program.mask,
            torch.zeros(len(scene), 1, dtype=torch.bool, device=scene.device),
        ]
        posterior = self.use_cvae and self.training and actions is not None
        if self.use_cvae:
            z = state.new_zeros(len(state), self.latent_dim)
            if posterior:
                if (
                    actions.shape != (len(scene), self.horizon, 7)
                    or valid_mask is None
                    or not valid_mask.any(-1).all()
                ):
                    raise ValueError("Invalid CVAE training chunk")
                context = state_token + visual.mean(1)
                x = torch.cat(
                    [
                        self.posterior_cls.expand(len(scene), -1, -1),
                        context[:, None],
                        self.posterior_action(actions),
                    ],
                    1,
                )
                mask = torch.cat(
                    [
                        torch.zeros(len(scene), 2, dtype=torch.bool, device=scene.device),
                        ~valid_mask,
                    ],
                    1,
                )
                stats = self.posterior(x + self.posterior_position, src_key_padding_mask=mask)[:, 0]
                mu, logvar = self.posterior_stats(stats).chunk(2, -1)
                logvar = logvar.clamp(-10, 10)
                z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
            tokens.append(self.style(z)[:, None] + self.types[3])
            padding.append(torch.zeros(len(scene), 1, dtype=torch.bool, device=scene.device))
        prediction = self.action_head(
            self.decoder(
                self.queries.repeat(len(scene), 1, 1),
                torch.cat(tokens, 1),
                memory_key_padding_mask=torch.cat(padding, 1),
            )
        )
        return (prediction, mu, logvar) if posterior else prediction
