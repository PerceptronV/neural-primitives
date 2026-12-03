import torch

from experiments.object_selection.model import SelectionConsumer, SelectionProducer
from language_regularisation.training.core import TensorRecords
from scripts.meta_structure_train import anchor, gradient, query


def test_anchor_updates_generator_through_frozen_resident_only():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    p = SelectionProducer("learned", 4, 4, score_normalisation="slot_layernorm")
    c = SelectionConsumer("learned", 4, 4).requires_grad_(False)
    batch = {
        "goal": torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8),
        "candidates": torch.randint(0, 256, (4, 7, 3, 32, 32), dtype=torch.uint8),
        "target": torch.tensor([0, 1, 2, 3]),
    }
    q = TensorRecords(batch, tuple(map(str, range(4))), ("a", "b", "a", "b"), "train_outer_query")
    before = {k: v.clone() for k, v in c.state_dict().items()}
    anchor(p, c, q, "cpu").backward()
    assert gradient(p).norm() > 0
    assert all(v.grad is None for v in c.parameters())
    assert all(torch.equal(before[k], v) for k, v in c.state_dict().items())


def test_outer_query_pairing_is_condition_independent():
    q = TensorRecords(
        {"x": torch.arange(100)[:, None]},
        tuple(map(str, range(100))),
        tuple(str(i % 4) for i in range(100)),
        "train_outer_query",
    )
    cfg = {"query_records": 16}
    a, ai = query({"train_outer_query": q}, cfg, 1, 3)
    b, bi = query({"train_outer_query": q}, cfg, 1, 3)
    assert ai == bi and a.record_ids == b.record_ids
    assert ai != query({"train_outer_query": q}, cfg, 0, 3)[1]
