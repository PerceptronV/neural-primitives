import json
from pathlib import Path

import pytest

from experiments.object_selection.cycle_experiment import fresh_models
from language_regularisation.common.provenance import module_hash, seed_for
from scripts.report_selection_cycle_consistency import verify_fresh_initials


@pytest.mark.parametrize("slots,alphabet", [(3, 4), (16, 8)])
def test_report_checks_declared_architecture_and_rejects_foreign_initials(slots, alphabet):
    cfg = json.loads(Path("configs/object_selection/fresh_contrastive_cycle16x8.json").read_text())
    cfg.update(slots=slots, alphabet=alphabet)
    p, c = fresh_models(cfg, "cpu")
    identity = module_hash(p), module_hash(c), seed_for("task-order", cfg["seed"])
    verify_fresh_initials(cfg, identity)
    with pytest.raises(ValueError, match="Initial model hashes"):
        verify_fresh_initials(cfg, ("foreign", identity[1], identity[2]))
    with pytest.raises(ValueError, match="Initial model hashes"):
        verify_fresh_initials(cfg, (identity[0], identity[1], identity[2] + 1))
    with pytest.raises(ValueError, match="Initial model hashes"):
        verify_fresh_initials({**cfg, "slots": slots + 1}, identity)
