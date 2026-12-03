"""Guards for primitive-semantic analysis, independent of historical checkpoints."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from primitive_semantics_nli import Executor, normal_form, apply_form
from primitive_semantics_search import transition, beam_search
from primitive_semantics_compile import compose, compile_library
from experiments.nli_paper_control.model import make_pair
from language_regularisation.models.symbolic import SymbolicConfig


def test_normal_form_recovers_wraparound_permutation():
    rng = np.random.default_rng(123)
    x = rng.integers(0, 100, (80, 20))
    permutation = rng.permutation(20).tolist()
    y = (x[:, permutation] + 97) % 100
    fitted = normal_form(x, y)
    assert fitted['calibration_token_accuracy'] == 1
    assert fitted['permutation'] == permutation
    assert fitted['offset'] == 97
    heldout = rng.integers(0, 100, (80, 20))
    np.testing.assert_array_equal(apply_form(heldout, fitted), (heldout[:, permutation] + 97) % 100)


def test_composition_order_and_raw_token_budget():
    a = (tuple(np.roll(np.arange(20), -2)), 7)
    b = (tuple(reversed(range(20))), 98)
    x = np.arange(20)[None]
    p, k = compose(a, b)
    np.testing.assert_array_equal((x[:, p] + k) % 100, ((x[:, a[0]] + a[1])[:, b[0]] + b[1]) % 100)
    library = compile_library([(a, (433, 56)), (b, (17,))], cap=3)
    assert all(len(code) <= 3 for code, _ in library.values())
    assert compose(a, b) in library
    assert compose(a, a) not in library


def test_varied_code_batch_matches_sequential_transitions():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    config = SymbolicConfig(observation_vocab=101, max_observation_length=20,
                            width=16, heads=2, feedforward=32, executor_layers=1,
                            encoder_layers=1, alphabet_size=4, program_length=4,
                            consumer_mode='categorical', categorical_state='soft')
    _, consumer = make_pair(config)
    ex = Executor.__new__(Executor)
    ex.d, ex.device, ex.dtype = consumer.eval(), 'cpu', consumer.embedding.dtype
    ex.original_ids = [0, 17, 433, 84]
    ex.reverse = {t: i for i, t in enumerate(ex.original_ids)}
    x = np.random.default_rng(12).integers(0, 100, (3, 20))
    codes = [(), (17,), (433, 84), (0, 17, 0), (84, 433, 17)]
    with torch.no_grad():
        states = ex.state(x)[None].expand(len(codes), -1, -1, -1).clone()
        actual = transition(ex, states, codes)
        for i, code in enumerate(codes):
            torch.testing.assert_close(actual[i], ex.macro(states[i], code), rtol=1e-5, atol=2e-7)
        selected, pool = beam_search(ex, x, x, [(17,), (433, 84)], token_cap=2, depth=2)
        assert selected['code'] == []  # Identity is retained as a real candidate.
        assert selected['support_nll'] == 0
        assert all(len(row['code']) <= 2 for row in pool)
