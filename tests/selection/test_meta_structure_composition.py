import numpy as np

from scripts.meta_structure_composition import transformations
from scripts.meta_structure_frozen import apply_rule


def test_both_composition_orders_are_outside_every_calibration_context():
    tasks = transformations()
    assert len(tasks) == 48
    assert len({(tuple(r["source"]), tuple(r["factors"])) for r in tasks}) == 48
    for r in tasks:
        source, target = np.array(r["source"]), np.array(r["factors"])
        assert (source != target).sum() == 2
        assert source[r["untouched_factor"]] == target[r["untouched_factor"]]
        assert all(sum(c) % 2 == 1 for _, c in r["contexts_in_both_orders"])
        maps = []
        for factor in [r["factor_a"], r["factor_b"]]:
            table = np.tile(np.arange(4), (4, 1))
            table[factor, source[factor]] = target[factor]
            maps.append({"kind": "symbol_lookup", "table": table.tolist()})
        z = np.array([[*source, 0]])
        ab = apply_rule(maps[1], apply_rule(maps[0], z))
        ba = apply_rule(maps[0], apply_rule(maps[1], z))
        assert np.array_equal(ab, ba)
        assert np.array_equal(ab[0, :3], target)


def test_variable_board_cache_matches_real_consumer_for_7_and_64_candidates():
    import torch

    from experiments.object_selection.model import SelectionConsumer
    from experiments.object_selection.teachability import code_program
    from scripts.meta_structure_composition import board_logits

    torch.set_num_threads(1)
    torch.manual_seed(17)
    consumer = SelectionConsumer("learned", 4, 4).eval()
    bank = torch.randint(0, 256, (128, 3, 64, 64), dtype=torch.uint8)
    codes = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
    with torch.inference_mode():
        features = consumer.vision(bank)
        for n in [7, 64]:
            candidates = torch.arange(2 * n).reshape(2, n)
            direct = consumer(bank[candidates], code_program(codes))
            cached = board_logits(consumer, features, candidates, codes)
            torch.testing.assert_close(cached, direct, rtol=1e-5, atol=1e-6)
