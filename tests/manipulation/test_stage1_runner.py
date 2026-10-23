"""Stage sequencing must not promote incomplete or unsuccessful evidence."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "cube_stage1_runner", Path(__file__).resolve().parents[2] / "scripts/run_cube_stage1.py"
)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def expert_records():
    return [
        {"category": [0, size, shape], "success": True}
        for size in range(4)
        for shape in range(4)
        for _ in range(10)
    ]


def test_expert_gate_requires_each_cell_and_retains_failures():
    rows = expert_records()
    rows[0]["success"] = False
    assert runner.expert_gate(rows)["passed"]
    assert runner.expert_gate(rows)["failures_retained"] == 1
    rows[1]["success"] = False
    assert not runner.expert_gate(rows)["passed"]  # Aggregate remains above 98%.
    assert not runner.expert_gate(rows[10:])["passed"]  # Missing shape-size cell.


@pytest.mark.parametrize("defect", ["missing", "duplicate", "unknown", "non_boolean"])
def test_policy_gate_rejects_incomplete_or_malformed_evidence(defect):
    rows = [{"record_id": str(i), "success": True} for i in range(10)]
    ids = [row["record_id"] for row in rows]
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows.append(rows[0])
    elif defect == "unknown":
        rows[0]["record_id"] = "other"
    else:
        rows[0]["success"] = "true"
    with pytest.raises(ValueError):
        runner.policy_score(rows, ids)


def test_student_gate_needs_both_competence_and_code_dependence():
    ids = list(map(str, range(10)))

    def rows(successes):
        return [{"record_id": key, "success": i < successes} for i, key in enumerate(ids)]

    assert runner.student_gate(rows(8), rows(7), ids)["passed"]
    assert not runner.student_gate(rows(7), rows(0), ids)["passed"]
    assert not runner.student_gate(rows(8), rows(8), ids)["passed"]
