import pytest

from language_regularisation.data.base import Episode
from language_regularisation.data.manifests import (
    PartitionAudit,
    generate_manifest,
    read_episodes,
    source_pool,
)
from language_regularisation.data.sequence import SequenceSource
from language_regularisation.data.serialization import TypedSerializer, collate_episodes


def test_final_first_generation_exact_budgets_and_separated_metadata(tmp_path):
    counts = {"train_fit": 9, "train_outer_query": 3, "val_id": 3, "test_id": 3, "test_ood": 7}
    one = generate_manifest(SequenceSource("COMPOSE"), tmp_path / "one", counts, diagnostic=True)
    two = generate_manifest(SequenceSource("COMPOSE"), tmp_path / "two", counts, diagnostic=True)
    assert one["accepted_counts"] == counts
    assert one["status"] == "complete"
    assert one["generation_order"] == [
        "test_ood",
        "test_id",
        "val_id",
        "train_outer_query",
        "train_fit",
    ]
    assert one["checksums"] == two["checksums"]
    assert one["composition_depth_counts"]["test_ood"] == {2: 3, 3: 2, 4: 2}
    episodes = list(read_episodes(tmp_path / "one/train_fit.jsonl"))
    assert all(set(e.to_dict()) == {"id", "partition", "support", "query"} for e in episodes)
    tensors = collate_episodes(episodes[:2], support_count=3)
    assert set(tensors) == {"support_x", "support_y", "query_x", "query_y"}
    assert tensors["support_x"].shape == (6, 3, 64)
    assert tensors["query_y"].shape == (6, 64)
    with pytest.raises(FileExistsError):
        generate_manifest(SequenceSource("COMPOSE"), tmp_path / "one", counts, diagnostic=True)


def test_metadata_in_learner_record_rejected():
    episode, _ = next(SequenceSource("SHIFT-L").candidates("train_fit"))
    bad = episode.to_dict() | {"source_program": "R1"}
    with pytest.raises(ValueError, match="metadata"):
        Episode.from_dict(bad)


def test_semantic_audit_rejects_equivalent_only_with_enough_evidence():
    audit = PartitionAudit()
    audit.reserve_semantics("same", 32)
    assert audit.reject_semantics("same", 32)
    assert not audit.reject_semantics("same", 3)
    assert not audit.reject_semantics("different", 256)
    assert audit.counters["semantic_audit_insufficient_valid_probes"] == 1
    audit.close()


def test_auxiliary_assignment_stable_and_disjoint():
    pools = {source_pool(f"source{i}") for i in range(1000)}
    assert pools == {"train", "development", "test"}
    assert source_pool("x0 = INPUT") == source_pool("x0 = INPUT")


def test_strict_decode_checks_trailing_tokens_and_types():
    codec = TypedSerializer()
    for value in (-50, 99, (), (0,), (-50, 99)):
        assert codec.decode_output(codec.encode_output(value)) == value
    tokens = list(codec.encode_output((1,)))
    tokens[-1] = codec.INT
    with pytest.raises(ValueError, match="end marker"):
        codec.decode_output(tokens)


def test_full_writer_excludes_semantically_equivalent_training_source(tmp_path):
    from language_regularisation.data.base import EpisodeSource, EvaluatorRecord, Pair
    from language_regularisation.data.deepcoder import execute

    class AdversarialSource(EpisodeSource):
        domain = "deepcoder"
        experiment = "LENGTH_GENERALIZATION"

        def candidates(self, partition, shard=0):
            reverse = "x0 = INPUT | x1 = Reverse x0"
            long_reverse = (
                reverse + " | x2 = Reverse x1 | x3 = Reverse x2 | x4 = Reverse x3 | x5 = Reverse x4"
            )
            sources = (
                [long_reverse]
                if partition == "test_ood"
                else [reverse, "x0 = INPUT | x1 = Sort x0"]
            )
            for index, source in enumerate(sources):
                pairs = tuple(Pair(((i, -i),), execute(source, ((i, -i),))) for i in range(1, 7))
                identifier = f"{partition}/{index}"
                yield (
                    Episode(identifier, partition, pairs[:3], pairs[3:]),
                    EvaluatorRecord(identifier, source, {"input_signature": ("list",)}),
                )

    counts = {"train_fit": 1, "train_outer_query": 0, "val_id": 0, "test_id": 0, "test_ood": 1}
    report = generate_manifest(AdversarialSource(), tmp_path / "semantic", counts, diagnostic=True)
    assert report["accepted_counts"] == counts
    assert report["rejections"]["train_fit"]["semantic_overlap_with_structural_test"] == 1
    assert next(read_episodes(tmp_path / "semantic/train_fit.jsonl")).id == "train_fit/1"


def test_shift_budgets_stay_balanced_after_candidate_rejection(tmp_path):
    # Eight accepted SHIFT-P examples must allocate 3/3/2 per partition.
    from language_regularisation.data.base import EvaluatorRecord

    class RepeatingSource(SequenceSource):
        def candidates(self, partition, shard=0):
            if partition == "train_fit":
                episode, metadata = next(super().candidates("test_id", shard))
                yield (
                    Episode("injected", partition, episode.support, episode.query),
                    EvaluatorRecord("injected", metadata.canonical_source, metadata.attributes),
                )
            yield from super().candidates(partition, shard)

    source = RepeatingSource("SHIFT-P")
    counts = {p: 8 for p in ("train_fit", "train_outer_query", "val_id", "test_id", "test_ood")}
    report = generate_manifest(source, tmp_path / "shifts", counts, diagnostic=True)
    assert all(sorted(c.values()) == [2, 3, 3] for c in report["shift_function_counts"].values())
    assert report["rejections"]["train_fit"]["Repeated source/input pair across partitions."] == 1
