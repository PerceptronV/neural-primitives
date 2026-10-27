import pytest

from scripts.evaluate_selection_seed_ood import decoder_seeds


def test_declared_decoder_seeds_preserve_labels_and_reject_duplicates():
    assert decoder_seeds({}) == [2000, 2001]
    assert decoder_seeds({"consumer_seeds": [2007]}) == [2007]
    assert decoder_seeds({"consumer_seeds": list(range(2002, 2010))}) == list(range(2002, 2010))
    for bad in [[], [2002, 2002], ["2002"], [True], 2002]:
        with pytest.raises(ValueError):
            decoder_seeds({"consumer_seeds": bad})


def test_ood_decoder_seed_namespace_includes_encoder_seed():
    from language_regularisation.common.provenance import seed_for
    from scripts.evaluate_selection_seed_ood import actual_decoder_seed

    assert actual_decoder_seed({}, 2000) == seed_for("selection-evaluation-consumer", 0, 2000)
    seeds = [actual_decoder_seed({"generator_seed": i}, 2000) for i in range(6)]
    assert len(set(seeds)) == 6
    for i, seed in enumerate(seeds):
        assert seed == seed_for("selection-evaluation-consumer", i, 2000)
    with pytest.raises(ValueError):
        actual_decoder_seed({"generator_seed": "1"}, 2000)
