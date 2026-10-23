"""Pre-implementation guards: malformed evidence must never reach learners."""

import pytest

from language_regularisation.data.base import Episode, Pair
from language_regularisation.data.manifests import PartitionAudit
from language_regularisation.data.serialization import TypedSerializer


def test_duplicate_support_query_is_rejected():
    p = Pair(((1, 2),), (2, 1))
    with pytest.raises(ValueError, match="distinct"):
        Episode("bad", "train_fit", (p,), (p,))


def test_serializer_never_truncates():
    with pytest.raises(ValueError, match="length"):
        TypedSerializer().encode_inputs((tuple(range(99)),))


def test_typed_output_scalar_is_not_list():
    codec = TypedSerializer()
    assert codec.encode_output(3) != codec.encode_output((3,))
    assert codec.decode_output(codec.encode_output(3)) == 3
    assert codec.decode_output(codec.encode_output((3,))) == (3,)
    with pytest.raises(ValueError):
        codec.decode_output((codec.INT, codec.EOS) + (codec.PAD,) * 62)


def test_cross_partition_pair_leakage_rejected():
    audit = PartitionAudit()
    audit.add("f", "test_id", (((1, 2),),))
    with pytest.raises(ValueError, match="pair"):
        audit.add("f", "train_fit", (((1, 2),),))


def test_final_ood_source_program_excluded():
    audit = PartitionAudit()
    audit.reserve_ood("canonical-source")
    with pytest.raises(ValueError, match="source"):
        audit.add("canonical-source", "val_id", (((4, 5),),))


def test_unrecognised_partition_rejected():
    with pytest.raises(ValueError, match="partition"):
        Episode("bad", "val_ood", (Pair(((1,),), (1,)),), (Pair(((2,),), (2,)),))


def test_manifest_cannot_relabel_a_final_episode_as_training(tmp_path):
    from language_regularisation.data.manifests import generate_manifest
    from language_regularisation.data.sequence import SequenceSource

    class BadSource(SequenceSource):
        def candidates(self, partition, shard=0):
            yield next(super().candidates("test_ood", shard))

    counts = {"train_fit": 1, "train_outer_query": 0, "val_id": 0, "test_id": 0, "test_ood": 0}
    with pytest.raises(ValueError, match="partition mismatch"):
        generate_manifest(BadSource("SHIFT-L"), tmp_path / "bad", counts, diagnostic=True)
