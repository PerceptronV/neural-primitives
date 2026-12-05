from importlib import import_module
from pathlib import Path


def test_passing_subsets_can_be_nonmonotone_and_share_required_changes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    report = import_module("nli_five_change_report")
    # No single-bit deletion of 11111 passes, but a proper two-edit subset does.
    result = report.criterion({"11000", "10010", "11111"})
    assert result["minimal"] == ["10010", "11000"]
    assert result["required_in_all_passing"] == [report.FACTORS[0]]
    assert result["count"] == 3
    assert report.criterion(set()) == dict(count=0, passing=[], minimal=[], required_in_all_passing=[])


def test_both_bank_criterion_requires_the_same_configuration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    report = import_module("nli_five_change_report")
    rows = {(arm, seed): dict(primary=int(arm in {"author", "01111", "10111"}),
                              fresh=int(arm in {"author", "01111", "00111"}))
            for arm in (*report.CELLS, "author") for seed in report.SEEDS}
    result = report.analyse(rows, dict(primary=192, fresh=1536))
    assert result["complete"]
    assert result["thresholds"]["both"]["passing"] == ["01111"]
    assert result["drop_one"]["11111"][report.FACTORS[0]] == "01111"
    assert result["thresholds"]["primary"]["required_in_all_passing"] == list(report.FACTORS[2:])
    assert result["effects"][report.FACTORS[0]]["primary"]["best_without"] == ["01111"]
