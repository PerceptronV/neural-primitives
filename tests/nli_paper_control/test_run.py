import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from experiments.nli_paper_control.model import make_pair, objective, set_temperatures
from experiments.nli_paper_control.run import evaluate, restore
from language_regularisation.common.interfaces import Program
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.training.core import BatchSchedule


@pytest.mark.parametrize("gumbel", [False, True])
def test_recovery_reproduces_remaining_updates_and_rejects_foreign_bindings(gumbel):
    torch.manual_seed(43)
    cfg = SymbolicConfig(observation_vocab=12, max_observation_length=6, width=8, heads=2,
                         feedforward=16, encoder_layers=1, executor_layers=1, alphabet_size=7,
                         program_length=2, consumer_mode="categorical",
                         channel="relaxed" if gumbel else "discrete", sample_relaxed=gumbel)
    annealing = {"strategy": "exponential", "steps": 3, "producer": {"start": 8., "end": .5},
                 "interpreter": {"start": 2., "end": .5}} if gumbel else None
    p, c = make_pair(cfg, annealing)
    opt = torch.optim.Adam(list(p.parameters()) + list(c.parameters()), lr=2e-4)
    sampler = BatchSchedule(9, 3, 14)
    x, y = torch.randint(1, 12, (9, 4, 6)), torch.randint(1, 12, (9, 4, 6))

    def update(producer, consumer, optimiser, schedule, step):
        set_temperatures(producer, consumer, annealing, step)
        ids = schedule.next()
        optimiser.zero_grad(set_to_none=True)
        loss, _ = objective(producer, consumer, x[ids], y[ids])
        loss.backward()
        optimiser.step()
        return loss.detach()

    update(p, c, opt, sampler, 1)
    run_config = {"updates": 3, "device": "cpu", "annealing": annealing}
    payload = copy.deepcopy({"config": run_config, "data_manifest_sha256": "data-hash",
        "source_hashes": {"model.py": "source-hash"}, "update": 1,
        "producer": p.state_dict(), "consumer": c.state_dict(), "optimiser": opt.state_dict(),
        "sampler_rng": sampler.rng.get_state(), "sampler_order": sampler.order,
        "sampler_offset": sampler.offset, "torch_rng": torch.get_rng_state(), "cuda_rng": []})
    expected = [update(p, c, opt, sampler, step) for step in (2, 3)]
    rp, rc = make_pair(cfg, annealing)
    ropt = torch.optim.Adam(list(rp.parameters()) + list(rc.parameters()), lr=2e-4)
    rsampler = BatchSchedule(9, 3, 999)
    with pytest.raises(ValueError, match="corpus"):
        restore(payload, run_config, "foreign-data", payload["source_hashes"], rp, rc, ropt, rsampler)
    with pytest.raises(ValueError, match="source"):
        restore(payload, run_config, "data-hash", {}, rp, rc, ropt, rsampler)
    assert restore(payload, run_config, "data-hash", payload["source_hashes"], rp, rc, ropt, rsampler) == 1
    actual = [update(rp, rc, ropt, rsampler, step) for step in (2, 3)]
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(list(p.parameters()) + list(c.parameters()), list(rp.parameters()) + list(rc.parameters())):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert p.config.temperature == rp.config.temperature
    assert c.config.temperature == rc.config.temperature
    assert sampler.offset == rsampler.offset
    assert torch.equal(sampler.rng.get_state(), rsampler.rng.get_state())
    assert {float(s["step"]) for s in ropt.state.values()} == {3.}
    with pytest.raises(ValueError, match="incomplete"):
        restore({**payload, "update": 3}, run_config, "data-hash", payload["source_hashes"], rp, rc, ropt, rsampler)


def test_fixed_list_accuracy_keeps_failed_queries_and_complete_identity_order(tmp_path):
    import numpy as np

    class Producer(nn.Module):
        config = SimpleNamespace(channel="discrete")

        def forward(self, x, y):
            values = F.one_hot(torch.zeros(len(x), 4, dtype=torch.long), 7).float()
            return Program(values, torch.ones(len(x), 4, dtype=torch.bool), "discrete", {"probabilities": values})

    class Consumer(nn.Module):
        def forward(self, x, program):
            return F.one_hot(x, 101).float()

    x = torch.randint(0, 100, (3, 6, 20), dtype=torch.uint8)
    y = x.clone()
    y[1, 4, 7] = (int(y[1, 4, 7]) + 1) % 100
    path = tmp_path / "predictions.npz"
    report = evaluate(Producer(), Consumer(), {"x": x, "y": y}, 2, "cpu", output=path)
    assert report["correct"] == 8 and report["queries"] == 9
    assert report["all_query_accuracy"] == 2 / 3
    saved = np.load(path)
    assert saved["correct"].shape == (3, 3)
    assert saved["correct"].sum() == 8
    assert saved["ordered_episode_indices"].tolist() == [0, 1, 2]


def test_hardened_validation_executes_argmax_without_noise_or_state_hardening(tmp_path):
    import json
    from pathlib import Path
    from unittest.mock import patch

    import numpy as np

    from experiments.nli_paper_control.run import evaluate_validation, validation_condition

    cfg = json.loads(Path('configs/nli_paper_control/compose_8x16_gumbel_hardval_v3.json').read_text())
    cfg.update(device='cpu', query_batch_size=2)
    model = {**cfg['model'], 'width': 8, 'heads': 2, 'feedforward': 16,
             'encoder_layers': 1, 'executor_layers': 1}
    torch.manual_seed(73)
    p, c = make_pair(SymbolicConfig(**model), cfg['annealing'])
    set_temperatures(p, c, cfg['annealing'], 100000)
    assert p.config.temperature == pytest.approx(.1)
    assert c.config.temperature == pytest.approx(.1)
    assert p.config.program_length == 8 and p.config.alphabet_size == 16
    x = torch.randint(0, 100, (3, 6, 20), dtype=torch.uint8)
    arrays = {'x': x, 'y': x.clone()}
    executed = []
    hook = c.register_forward_pre_hook(lambda module, args: executed.append(args[1].values.clone()))
    rng = torch.get_rng_state().clone()
    try:
        with patch('torch.nn.functional.gumbel_softmax', side_effect=AssertionError('Validation sampled')):
            result = evaluate_validation(p, c, arrays, cfg)
    finally:
        hook.remove()
    assert torch.equal(rng, torch.get_rng_state())
    assert result['condition'] == 'hard_code'
    assert result['queries'] == 9
    assert c.config.categorical_state == 'soft'
    expected = p(x[:, :3].long() + 1, x[:, :3].long() + 1).values.argmax(-1)
    actual = torch.cat(executed)
    assert actual.shape == (9, 8, 16)
    assert torch.equal(actual, F.one_hot(expected, 16).float().repeat_interleave(3, 0))
    path = tmp_path / 'hard.npz'
    evaluate(p, c, arrays, 2, 'cpu', condition='hard_code', output=path)
    saved = np.load(path)
    assert np.isin(saved['transmitted_values'], [0, 1]).all()
    assert not np.isin(saved['probabilities'], [0, 1]).all()
    assert validation_condition({}) == 'identity'
    with pytest.raises(ValueError, match='Validation'):
        validation_condition({'validation_condition': 'shuffled'})



def test_composition_corpus_binding_and_generation(tmp_path, monkeypatch):
    import json
    import sys
    from experiments.nli_paper_control.run import check_corpus_binding, launch, main

    old = {"seed": 1, "counts": {"train_fit": 3}}
    composed = {**old, "corpus_id": "nli-composed-seq-v1"}
    config = {"data_seed": 1, "counts": old["counts"], "corpus_id": composed["corpus_id"]}
    check_corpus_binding(config, composed)
    check_corpus_binding({}, old)
    for wrong in (old, {**composed, "seed": 2}, {**composed, "counts": {"train_fit": 2}}):
        with pytest.raises(ValueError, match="[Cc]orpus"):
            check_corpus_binding(config, wrong)
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config))
    (tmp_path / "manifest.json").write_text(json.dumps(old))
    target = tmp_path / "unused"
    with pytest.raises(ValueError, match="identity mismatch"):
        launch(config_file, tmp_path, target)
    monkeypatch.setattr(sys, "argv", ["run", "generate", "--config", str(config_file), "--output", str(target)])
    with pytest.raises(ValueError, match="nli_composed_dataset"):
        main()
    assert not target.exists()
