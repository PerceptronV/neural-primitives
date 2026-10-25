import copy
import json

import numpy as np
import pytest
import torch
from test_selection import tiny_data

from experiments.object_selection.model import (
    SelectionAdapter,
    SelectionConsumer,
    SelectionProducer,
)
from language_regularisation.training.core import TrainConfig
from language_regularisation.training.regimes import ordinary_training
from scripts.run_selection_stage3 import train_arm


@pytest.mark.parametrize("regime", ["persistent", "reset"])
def test_stage3_recording_preserves_training_and_retains_every_selected_candidate(tmp_path, regime):
    _, data = tiny_data()
    p = SelectionProducer(slots=4, score_normalisation="slot_layernorm")
    c = SelectionConsumer(slots=4)
    p_ref, c_ref = copy.deepcopy(p), copy.deepcopy(c)
    cfg = {
        "continuation_updates": 2,
        "batch_size": 2,
        "learning_rate": 0.001,
        "reset_period": 1,
        "snapshot_interval": 1,
        "snapshot_updates": 1,
        "snapshot_checkpoints": [0, 1],
        "snapshot_consumers": [3000],
        "generator_seed": 0,
        "parent_checkpoint_sha256": "test",
    }
    p, c, result = train_arm(
        tmp_path, p, c, {"slots": 4, "alphabet": 4}, data, cfg, regime, "cpu", {}
    )
    c_ref, reference = ordinary_training(
        p_ref,
        c_ref,
        lambda: SelectionConsumer(slots=4),
        SelectionAdapter(),
        data["train_fit"],
        data["train_outer_query"],
        data["val_id"],
        TrainConfig(
            updates=2,
            batch_size=2,
            learning_rate=0.001,
            gradient_clip=1,
            checkpoints=(2,),
            query_batch_size=128,
        ),
        regime="joint" if regime == "persistent" else "reset",
        seed=0,
        reset_period=1,
        selection_interval=2 if regime == "persistent" else 1,
    )
    for a, b in [(p, p_ref), (c, c_ref)]:
        assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert result["selected_update"] == reference["selected_update"]
    assert [x["update"] for x in result["snapshots"]] == [0, 1, 2]
    validation = [x for x in result["trace"] if x["event"] == "validation"]
    for row in validation:
        arrays = np.load(tmp_path / "resident" / f"update-{row['update']}" / "trials.npz")
        assert np.array_equal(arrays["target"], data["val_id"].target.numpy())
        assert float(arrays["correct"].mean()) == pytest.approx(row["exact_accuracy"])
    if regime == "reset":
        reset = [x for x in result["trace"] if x["event"] == "reset"]
        assert len(reset) == 1
        assert reset[0]["before_reset"]["code_ids"] == reset[0]["after_reset"]["code_ids"]
    assert json.loads((tmp_path / "gradient-progress.json").read_text())
