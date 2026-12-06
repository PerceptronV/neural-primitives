from itertools import combinations, product

import pytest

from experiments.nli_paper_control.phrase_dictionary import (
    PhraseDictionary,
    count_rank_certificate,
    fit_dictionary,
)


def brute_size(rows):
    candidates = sorted({r[i:j] for r in rows for i in range(len(r))
                         for j in range(i + 1, len(r) + 1)})
    for size in range(1, len(candidates) + 1):
        for subset in combinations(candidates, size):
            codec = PhraseDictionary(subset)
            if all(codec.encode(row) is not None for row in rows):
                return size


def test_pair_macro_and_arbitrary_phrase_length():
    for phrase in [(1, 2), (1, 2, 3, 4, 5)]:
        codec, report = fit_dictionary([phrase * 2, phrase * 3])
        assert codec.phrases == (phrase,)
        assert codec.decode(codec.encode(phrase * 4)) == phrase * 4
        assert report['solver_proved_optimal']
        assert report['rank_proved_optimal']


def test_matches_exhaustive_dictionary_search():
    # Independently enumerate all dictionaries on every pair of binary length-3 strings.
    for rows in combinations(list(product(range(2), repeat=3)), 2):
        codec, report = fit_dictionary(rows)
        assert len(codec.phrases) == brute_size(rows)
        assert report['solver_proved_optimal']


def test_coverage_boundaries_and_non_greedy_parsing():
    codec = PhraseDictionary([(1, 2), (1,), (2, 3)])
    assert codec.encode((1, 2, 3)) == (1, 2)  # Longest-prefix greedy would fail.
    assert codec.encode((3, 1)) is None
    assert codec.encode(()) == ()
    assert codec.decode(()) == ()
    assert PhraseDictionary.loads(codec.dumps()).phrases == codec.phrases
    codec, _ = fit_dictionary([(1, 2), (3, 4)])
    assert len(codec.phrases) == 2  # Never concatenate across programme boundaries.
    assert codec.encode((1,)) is None


def test_rank_witness_and_frequency_independence():
    rows = [(0, 0, 0), (0, 0, 1), (0, 0, 2)]
    cert = count_rank_certificate(rows)
    assert cert['rank'] == 3
    assert count_rank_certificate(cert['witness_programmes'])['rank'] == 3
    codec, report = fit_dictionary(rows)
    repeated, _ = fit_dictionary(rows + [rows[0]] * 50)
    assert len(codec.phrases) == len(repeated.phrases) == 3
    assert report['rank_proved_optimal']


def test_invalid_values_and_no_free_fallback():
    for bad in [[], [()], [(1.0, 2)], [(True, 2)], [(-1, 2)]]:
        with pytest.raises(ValueError):
            fit_dictionary(bad)
    for phrases in [[()], [(1,), (1,)]]:
        with pytest.raises(ValueError):
            PhraseDictionary(phrases)
    codec = PhraseDictionary([(1, 2)])
    assert codec.encode((1, 99)) is None
    with pytest.raises(ValueError):
        codec.decode((1,))


def test_partial_coverage_counts_episodes_and_preserves_failures():
    rows = [(1, 2)] * 10 + [(3, 4)]
    codec, report = fit_dictionary(rows, max_symbols=1)
    assert codec.phrases == ((1, 2),)
    assert report['solver_proved_optimal']
    assert report['covered_training_episodes'] == 10
    assert report['dropped_training_programmes'] == [{'programme': (3, 4), 'episodes': 1}]
    assert codec.encode((3, 4)) is None
    assert not report['rank_proved_optimal']
    for budget in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            fit_dictionary(rows, max_symbols=budget)


def test_partial_coverage_matches_exhaustive_search():
    rows = [(0, 0, 1)] * 3 + [(0, 1, 1)] * 2 + [(1, 1, 1)]
    candidates = sorted({r[i:j] for r in rows for i in range(len(r))
                         for j in range(i + 1, len(r) + 1)})
    for budget in (1, 2):
        optimum = max(sum(PhraseDictionary(subset).encode(r) is not None for r in rows)
                      for subset in combinations(candidates, budget))
        codec, report = fit_dictionary(rows, max_symbols=budget)
        assert len(codec.phrases) <= budget
        assert report['covered_training_episodes'] == optimum
        assert report['solver_proved_optimal']
