import pytest
import torch

from language_regularisation.analysis.interventions import (
    WholeProgramRecoder,
    rename_symbols,
    vocabulary_aligned_drift,
)
from language_regularisation.analysis.statistics import (
    paired_hierarchical_interval,
    time_to_threshold,
)
from language_regularisation.common.interfaces import Program


def program():
    ids = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    return Program(torch.nn.functional.one_hot(ids, 2).float(), torch.ones(4, 2, dtype=torch.bool))


def test_recode_preserves_information_and_rejects_nonbijection():
    p = program()
    q = WholeProgramRecoder(p, 3)(p)
    assert len(set(map(tuple, q.ids.tolist()))) == 4
    with pytest.raises(ValueError):
        rename_symbols(p, [0, 0])
    r = rename_symbols(p, [1, 0])
    assert vocabulary_aligned_drift(p.ids, r.ids, 2)["aligned_token_change"] == 0


def test_nested_replication_and_censoring_cannot_be_dropped():
    left = {0: {0: 0.5, 1: 0.7}, 1: {0: 0.6, 1: 0.8}}
    right = {0: {0: 0.3, 1: 0.5}, 1: {0: 0.4, 1: 0.6}}
    assert paired_hierarchical_interval(left, right, resamples=20)["lower"] > 0
    with pytest.raises(ValueError):
        paired_hierarchical_interval({0: {0: 0.5}}, {0: {0: 0.4}})
    with pytest.raises(ValueError):
        paired_hierarchical_interval(left, {0: {0: 0.3}, 1: {0: 0.4}})
    result = time_to_threshold(
        [{"updates": 0, "exact_accuracy": 0}, {"updates": 128, "exact_accuracy": 0.5}], 0.8
    )
    assert not result["event"] and result["updates"] == 128


def test_factor_mapping_cannot_be_selected_on_final_ood():
    from language_regularisation.analysis.structure import fit_factor_probe

    with pytest.raises(ValueError, match="before final"):
        fit_factor_probe(
            [[0, 0, 0], [1, 1, 1]], [[0, 0, 0], [1, 1, 1]], alphabet=4, partition="test_ood"
        )


def test_every_figure_has_shareable_and_paper_pdf_and_plotted_values(tmp_path):
    from language_regularisation.analysis.figures import save_figure, use_headless

    plt = use_headless()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0.1, 0.2])
    with pytest.raises(ValueError):
        save_figure(fig, tmp_path / "missing.pdf")
    save_figure(
        fig,
        tmp_path / "curve.pdf",
        title="Diagnostic",
        data=[{"x": 0, "accuracy": 0.1}, {"x": 1, "accuracy": 0.2}],
        close=True,
    )
    assert (tmp_path / "curve.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "curve.titled.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "curve.csv").read_text().splitlines()[1] == "0,0.1"


def test_task_resampling_requires_complete_paired_grid():
    from language_regularisation.analysis.statistics import paired_generator_consumer_task_interval

    left = {(g, c, t): 0.6 for g in range(2) for c in range(2) for t in range(3)}
    right = {key: 0.4 for key in left}
    result = paired_generator_consumer_task_interval(left, right, resamples=20)
    assert result["lower"] == pytest.approx(0.2) and result["upper"] == pytest.approx(0.2)
    left.pop((0, 0, 0))
    right.pop((0, 0, 0))
    with pytest.raises(ValueError, match="Incomplete"):
        paired_generator_consumer_task_interval(left, right, resamples=20)
