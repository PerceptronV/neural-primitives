from torch import nn

from .consumer import ACTConsumer, CVAEACTConsumer, cvae_loss, masked_l1
from .producer import DirectExemplarProducer, ExemplarProducer, OracleFactorProducer

__all__ = [
    "ACTConsumer",
    "CVAEACTConsumer",
    "DirectExemplarPolicy",
    "DirectExemplarProducer",
    "ExemplarProducer",
    "OracleFactorProducer",
    "cvae_loss",
    "masked_l1",
]


class DirectExemplarPolicy(nn.Module):
    """Separate no-bottleneck visual-exemplar upper bound."""

    def __init__(self, **kwargs):
        super().__init__()
        self.producer = DirectExemplarProducer()
        self.consumer = ACTConsumer(alphabet=256, slots=64, channel="continuous", **kwargs)

    def forward(self, exemplar, scene, state):
        return self.consumer(scene, state, self.producer(exemplar))
