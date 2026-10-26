import pytest

from scripts.evaluate_selection_seed_ood import decoder_seeds


def test_declared_decoder_seeds_preserve_labels_and_reject_duplicates():
    assert decoder_seeds({}) == [2000, 2001]
    assert decoder_seeds({"consumer_seeds": [2007]}) == [2007]
    assert decoder_seeds({"consumer_seeds": list(range(2002, 2010))}) == list(range(2002, 2010))
    for bad in [[], [2002, 2002], ["2002"], [True], 2002]:
        with pytest.raises(ValueError):
            decoder_seeds({"consumer_seeds": bad})
