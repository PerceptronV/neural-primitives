import numpy as np
import pytest

from experiments.nli_paper_control.compression import HuffmanCodec


@pytest.mark.parametrize('mode', ['token', 'program'])
def test_roundtrip_unseen_and_serialised_codec(mode):
    fit = [(0, 0, 0, 56)] * 10 + [(433, 0, 0, 84)] * 3
    codec = HuffmanCodec.fit(fit, mode=mode)
    frozen = codec.dumps()
    reloaded = HuffmanCodec.loads(frozen)
    # Novel combination of known symbols and a completely unseen symbol511.
    new = [(84, 433, 56, 0), (511, 510, 1, 2)]
    packet = codec.encode(new)
    assert reloaded.decode(packet) == new
    assert reloaded.dumps() == frozen == codec.dumps()
    assert codec.statistics(packet)['programmes'] == 2
    assert codec.decode(codec.encode([])) == []


@pytest.mark.parametrize('mode', ['token', 'program'])
def test_random_all_symbols_and_partition_boundaries(mode):
    rng = np.random.default_rng(12)
    codec = HuffmanCodec.fit([(0, 0, 0, 0)], mode=mode)
    rows = rng.integers(0, 512, (200, 4)).tolist()
    assert codec.decode(codec.encode(rows)) == list(map(tuple, rows))
    for row in rows[:12]:
        assert codec.decode(codec.encode([row])) == [tuple(row)]


def test_deterministic_fit_and_corruption():
    rows = [(0, 0, 3, 4), (2, 1, 5, 6)] * 3
    codec = HuffmanCodec.fit(rows)
    assert codec.dumps() == HuffmanCodec.fit(list(reversed(rows))).dumps()
    packet = codec.encode(rows)
    for bad in [packet[:-1], packet + b'\x00', packet[:20],
                packet[:55] + bytes([packet[55] ^ 1]) + packet[56:]]:
        with pytest.raises(ValueError):
            codec.decode(bad)
    with pytest.raises(ValueError, match='Wrong codec'):
        HuffmanCodec.fit(rows, mode='program').decode(packet)


def test_rejects_soft_values_wrong_shapes_and_bad_dictionary():
    codec = HuffmanCodec.fit([(0, 0, 0, 0)])
    for rows in [[(0.0, 0, 0, 0)], [(512, 0, 0, 0)], [(0, 0)], [(True, 0, 0, 0)]]:
        with pytest.raises(ValueError):
            codec.encode(rows)
    with pytest.raises(ValueError):
        HuffmanCodec.fit([])
    with pytest.raises(ValueError, match='prefix'):
        HuffmanCodec(512, 4, 'token', [(None, 1), ((0,), 1), ((1,), 1)])
    with pytest.raises(ValueError, match='escape'):
        HuffmanCodec(512, 4, 'token', [((0,), 1)])
