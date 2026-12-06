from importlib import import_module
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.nli_paper_control.composed_local import LocalCompositionNLI
from scripts.nli_composed_lab_train import ARCH


def test_compact_local_composition_matches_winning_arm(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    model_for = import_module("nli_five_change_ablation").model_for
    dims = dict(seq_len=10, alphabet_size=10, program_len=4, vocab_size=32,
                d_model=64, n_heads=4, d_ff=128, n_encoder_layers=1, n_decoder_layers=1,
                pos_enc="sine")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47200)
        reference = model_for("11010")
        torch.manual_seed(47200)
        local = LocalCompositionNLI(**dims)
        x = (torch.arange(80).reshape(2, 4, 10) * 7) % 10
        y = x.roll(shifts=2, dims=-1)
        query = x[:, 0]
        torch.manual_seed(190)
        ref_scores = reference.logits(reference.encode(x, y))
        ref_program = F.gumbel_softmax(ref_scores, tau=8.0)
        ref_logp = reference.interpret(query, ref_program, 2.0)
        torch.manual_seed(190)
        pi, program, scores = local(x, y, query, 8.0, 2.0)
        for actual, expected in ((scores, ref_scores), (program, ref_program), (pi.log(), ref_logp)):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        for logp in (ref_logp, pi.log()):
            (-logp.gather(-1, y[:, 0, :, None]).sum()).backward()
        original_params = list(reference.parameters())
        scaled_params = list(local.parameters())
        assert len(original_params) == len(scaled_params)
        for ref, actual in zip(original_params, scaled_params, strict=True):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
            assert (actual.grad is None) == (ref.grad is None)
            if actual.grad is not None:
                torch.testing.assert_close(actual.grad, ref.grad, rtol=8e-5, atol=3e-5)


def test_full_local_architecture_has_eight_slots_and_preserves_pad_mass():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(52)
        model = LocalCompositionNLI(**ARCH)
        g, d = model.producer, model.consumer
        assert d.embedding is not g.embedding.weight
        assert d.embedding.shape == g.embedding.weight.shape == (101, 128)
        assert len(d.transition) == 2 and all(layer.cross is None for layer in d.transition)
        assert 0.018 < d.control.embedding.std().item() < 0.022
        assert 0.018 < d.embedding.std().item() < 0.022
        xs = (torch.arange(80).reshape(1, 4, 20) * 11) % 100
        ys = xs.flip(-1)
        program, scores = model.encode(xs, ys, tau_e=None)
        assert program.shape == scores.shape == (1, 8, 512)
        torch.testing.assert_close(program, scores.softmax(-1))
        skips = F.one_hot(torch.zeros(1, 8, dtype=torch.long), 512).float()
        result = model.interpret(xs[:, 0], skips, tau_d=None)
        torch.testing.assert_close(result, F.one_hot(xs[:, 0], 100).float(), atol=1e-8, rtol=0)
        # The compact local interpreter includes padding among its internal competitors.
        # Giving pad and 100 raw values equal scores leaves only 100/101 visible mass.
        with torch.no_grad():
            d.readout.weight.zero_()
            d.readout.bias.zero_()
        instruction = F.one_hot(torch.ones(1, 1, dtype=torch.long), 512).float()
        pi = model.interpret(xs[:, 0], instruction, tau_d=None)
        torch.testing.assert_close(pi, torch.full_like(pi, 1 / 101))


def test_prenorm_and_scale_are_independent_interventions():
    from experiments.nli_paper_control.composed_prenorm import PreNormCompositionNLI

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(52)
        old = LocalCompositionNLI(**ARCH)
        torch.manual_seed(52)
        new = PreNormCompositionNLI(**ARCH, d_value_std=1., d_instruction_std=.1)
        assert all(layer.norm_first for layer in new.producer.pair_encoder.encoder.layers)
        factors = {"consumer.embedding": 50., "consumer.control.embedding": 5.}
        for name, weight in old.state_dict().items():
            torch.testing.assert_close(new.state_dict()[name], weight * factors.get(name, 1.), atol=0, rtol=0)
        x = torch.randn(3, 20, 128)
        for block in new.consumer.transition:
            a = block.norm1(x)
            h = x + block.attention(a, a)
            torch.testing.assert_close(block(x), h + block.feedforward(block.norm2(h)))
