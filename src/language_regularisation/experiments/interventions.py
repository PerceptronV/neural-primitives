"""Frozen-interface interventions with paired fresh consumers and explicit coverage.

All fitted recoding catalogues use train_fit evidence only. Query outputs never
fit a map. Whole-program bijections fail openly on uncatalogued query codes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.analysis.interventions import (
    WholeProgramRecoder,
    code_statistics,
    remove_code,
    rename_symbols,
)
from language_regularisation.analysis.structure import (
    FactorProbe,
    category_code_diagnostics,
    fit_factor_probe,
)
from language_regularisation.common.interfaces import Producer, Program
from language_regularisation.common.provenance import (
    frozen_values,
    module_hash,
    seed_for,
    write_json,
)
from language_regularisation.training.acquisition import acquire
from language_regularisation.training.core import ManipulationAdapter, SymbolicAdapter, TrainConfig

from .io import load_records, new_run


def _evidence(batch, adapter):
    if isinstance(adapter, SymbolicAdapter):
        return batch["support_x"], batch["support_y"]
    if isinstance(adapter, ManipulationAdapter):
        return (batch["oracle_factors" if adapter.privileged_oracle else "exemplar"],)
    raise TypeError(
        "Intervention collection requires a declared symbolic or manipulation evidence adapter"
    )


def evidence_keys(evidence):
    result = []
    for row in range(len(evidence[0])):
        digest = hashlib.sha256()
        for tensor in evidence:
            value = tensor[row].detach().cpu().contiguous()
            digest.update(str((str(value.dtype), tuple(value.shape))).encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        result.append(digest.hexdigest())
    return result


def collect_catalogue(producer, adapter, records, *, batch_size=64, device="cpu"):
    if records.partition != "train_fit":
        raise ValueError("Intervention maps may fit train_fit only")
    examples = {}
    values = []
    masks = []
    with frozen_values(producer, detach=True):
        for start in range(0, len(records), batch_size):
            batch = records.batch(slice(start, start + batch_size), device)
            evidence = _evidence(batch, adapter)
            program = producer(*evidence).validate().detached()
            if program.channel != "discrete":
                raise ValueError("These symbol interventions require a hard discrete interface")
            for key, ids, mask in zip(
                evidence_keys(evidence), program.ids.cpu(), program.mask.cpu()
            ):
                row = {"ids": ids.tolist(), "mask": mask.tolist()}
                if key in examples and examples[key] != row:
                    raise ValueError("Frozen producer is not deterministic on identical evidence")
                examples[key] = row
            values.append(program.values.cpu())
            masks.append(program.mask.cpu())
    program = Program(torch.cat(values), torch.cat(masks))
    return {
        "partition": "train_fit",
        "query_targets_used": 0,
        "source_hash": module_hash(producer),
        "shape": list(program.values.shape[1:]),
        "statistics": code_statistics(program),
        "examples": examples,
    }


def _catalogue_program(catalogue):
    rows = [catalogue["examples"][key] for key in sorted(catalogue["examples"])]
    ids = torch.tensor([r["ids"] for r in rows])
    mask = torch.tensor([r["mask"] for r in rows], dtype=torch.bool)
    return Program(F.one_hot(ids, catalogue["shape"][1]).float(), mask)


class FrozenRecodedProducer(Producer):
    """Same hard channel dimensions, frozen source values, no auxiliary payload."""

    def __init__(self, base, catalogue, declaration):
        super().__init__()
        self.base = base
        self.config = getattr(base, "config", None)
        self.channel = "discrete"
        if catalogue["source_hash"] != module_hash(base):
            raise ValueError("Recoding catalogue belongs to another producer")
        self.catalogue = catalogue
        self.declaration = dict(declaration)
        self.kind = declaration["kind"]
        self.seed = int(declaration.get("seed", 0))
        if self.kind not in {
            "identity",
            "rename",
            "whole_program",
            "remove_slot",
            "swap_slots",
            "no_code",
            "random",
            "shuffle_codes",
            "shuffle_known",
        }:
            raise ValueError("Unknown frozen intervention")
        self.training_codes = _catalogue_program(catalogue)
        self.recoder = WholeProgramRecoder(self.training_codes, self.seed)
        self.keys = sorted(catalogue["examples"])
        rng = np.random.default_rng(self.seed)
        self.shuffle_order = rng.permutation(len(self.keys)).tolist()
        self.shuffle_mapping = dict(zip(self.keys, self.shuffle_order))
        vocab = catalogue["shape"][1]
        # The symbolic skip ID has architectural meaning and is not exchangeable.
        fixed = getattr(self.config, "skip_id", None)
        movable = [i for i in range(vocab) if i != fixed]
        self.permutation = list(range(vocab))
        for src, dst in zip(movable, rng.permutation(movable).tolist()):
            self.permutation[src] = dst
        self.declaration.update(
            permutation=self.permutation if self.kind == "rename" else None,
            fixed_skip_id=fixed if self.kind == "rename" else None,
            unknown_evidence_policy="hash samples fixed training catalogue"
            if self.kind == "shuffle_codes"
            else None,
        )
        payload = json.dumps(
            {"declaration": self.declaration, "catalogue": catalogue},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        self.register_buffer(
            "intervention_fingerprint",
            torch.tensor(list(hashlib.sha256(payload).digest()), dtype=torch.uint8),
        )

    def forward(self, *evidence):
        with torch.no_grad():
            program = self.base(*evidence).detached().validate()
            if (
                program.channel != "discrete"
                or list(program.values.shape[1:]) != self.catalogue["shape"]
            ):
                raise ValueError("Intervention changed the declared channel")
            if self.kind == "identity":
                result = program
            elif self.kind == "rename":
                result = rename_symbols(program, self.permutation)
            elif self.kind == "whole_program":
                result = self.recoder(program)
            elif self.kind == "no_code":
                result = remove_code(program)
            elif self.kind == "remove_slot":
                slot = int(self.declaration.get("slot", 0))
                if not 0 <= slot < program.values.shape[1]:
                    raise ValueError("Removed slot outside channel")
                ids = program.ids.clone()
                ids[:, slot] = int(self.declaration.get("replacement_symbol", 0))
                result = Program(
                    F.one_hot(ids, program.values.shape[-1]).to(program.values),
                    program.mask.clone(),
                )
            elif self.kind == "swap_slots":
                a, b = map(int, self.declaration.get("slots", (0, 1)))
                if not 0 <= min(a, b) <= max(a, b) < program.values.shape[1]:
                    raise ValueError("Swapped slot outside channel")
                values = program.values.clone()
                active = program.mask[:, a] & program.mask[:, b]
                values[active, a] = program.values[active, b]
                values[active, b] = program.values[active, a]
                result = Program(values, program.mask.clone())
            else:
                ids = []
                masks = []
                slots, vocab = self.catalogue["shape"]
                for key in evidence_keys(evidence):
                    if self.kind == "random":
                        generator = torch.Generator().manual_seed(
                            seed_for("random-goal", self.seed, key)
                        )
                        ids.append(torch.randint(vocab, (slots,), generator=generator))
                        masks.append(torch.ones(slots, dtype=torch.bool))
                    else:
                        index = self.shuffle_mapping.get(key)
                        if index is None:
                            if self.kind == "shuffle_known":
                                raise ValueError(
                                    "Evidence outside fixed training shuffle catalogue"
                                )
                            index = seed_for("shuffle-unseen", self.seed, key) % len(self.keys)
                        ids.append(self.training_codes.ids[index])
                        masks.append(self.training_codes.mask[index])
                result = Program(
                    F.one_hot(torch.stack(ids), vocab).to(program.values),
                    torch.stack(masks).to(program.mask.device),
                )
            if result.values.shape != program.values.shape:
                raise RuntimeError("Intervention changed hard-channel dimensions")
            return result.detached().validate()


def _coverage(producer, adapter, records, recoder, *, batch_size, device):
    covered = 0
    unknown = []
    with frozen_values(producer, detach=True):
        for start in range(0, len(records), batch_size):
            batch = records.batch(slice(start, start + batch_size), device)
            program = producer(*_evidence(batch, adapter)).validate()
            ok = recoder.covers(program)
            covered += sum(ok)
            unknown.extend(
                identifier
                for identifier, known in zip(records.record_ids[start : start + len(ok)], ok)
                if not known
            )
    return {
        "covered": covered,
        "total": len(records),
        "fraction": covered / len(records),
        "unknown_record_ids": unknown,
    }


def run_acquisition_interventions(
    producer,
    factory,
    adapter,
    fit,
    query,
    settings,
    output,
    *,
    conditions,
    learner_seeds,
    extra_queries=None,
    checkpoint_evaluator=None,
):
    """Paired fixed-budget learner runs; a failed recoding remains a reported condition."""
    out = new_run(output)
    before = module_hash(producer)
    try:
        names = [condition.get("name", condition["kind"]) for condition in conditions]
        if len(set(names)) != len(names) or not names:
            raise ValueError("Unique nonempty intervention names required")
        if any(
            not name
            or any(
                c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                for c in name
            )
            for name in names
        ):
            raise ValueError("Intervention names must be safe filename labels")
        if not learner_seeds or len(set(learner_seeds)) != len(learner_seeds):
            raise ValueError("Unique predeclared learner seeds required")
        with FlopCounterMode(display=False) as counter:
            catalogue = collect_catalogue(
                producer, adapter, fit, batch_size=settings.query_batch_size, device=settings.device
            )
        result = {
            "source_hash": before,
            "catalogue": catalogue,
            "conditions": {},
            "learner_seeds": list(learner_seeds),
            "catalogue_flops": int(counter.get_total_flops()),
            "settings": asdict(settings),
            "interpretation": "Finite train-catalogue controls; coverage failures are outcomes, not dropped trials",
        }
        for name, condition in zip(names, conditions):
            recoded = FrozenRecodedProducer(producer, catalogue, condition).to(settings.device)
            record = {
                "declaration": recoded.declaration,
                "producer_hash": module_hash(recoded),
                "channel_shape": catalogue["shape"],
                "trials": [],
            }
            result["conditions"][name] = record
            with FlopCounterMode(display=False) as counter:
                record["coverage"] = {
                    label: _coverage(
                        producer,
                        adapter,
                        data,
                        recoded.recoder,
                        batch_size=settings.query_batch_size,
                        device=settings.device,
                    )
                    for label, data in {"query": query, **(extra_queries or {})}.items()
                }
            record["coverage_flops"] = int(counter.get_total_flops())
            if condition["kind"] == "whole_program" and any(
                x["covered"] != x["total"] for x in record["coverage"].values()
            ):
                record["status"] = "uncovered_query_codes"
                write_json(out / "interventions.json", result)
                continue
            try:
                for seed in learner_seeds:
                    trial = acquire(
                        recoded,
                        factory,
                        adapter,
                        fit,
                        query,
                        settings,
                        seed=seed,
                        extra_queries=extra_queries,
                        checkpoint_evaluator=checkpoint_evaluator,
                    )
                    record["trials"].append(
                        {"learner_seed": seed, "curve": trial.curve, "costs": trial.costs}
                    )
                    torch.save(
                        {
                            "consumer": trial.consumer.state_dict(),
                            "producer_hash": trial.producer_hash,
                            "source_hash": before,
                            "intervention": recoded.declaration,
                            "catalogue": catalogue,
                            "seed": seed,
                        },
                        out / f"{name}-{seed}.pt",
                    )
                record["status"] = "complete"
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                record.update(status="failed", error=repr(exc))
            write_json(out / "interventions.json", result)
        if module_hash(producer) != before:
            raise RuntimeError("Intervention suite mutated the source producer")
        write_json(
            out / "complete.json",
            {
                "status": "complete",
                "source_hash": before,
                "condition_statuses": {k: v["status"] for k, v in result["conditions"].items()},
            },
        )
        return result
    except Exception as exc:
        write_json(out / "failed.json", {"status": "failed", "error": repr(exc)})
        raise


def symbolic(checkpoint, data_dir, output, config, *, final=False):
    from language_regularisation.models.symbolic import make_consumer

    from .io import read_manifest
    from .symbolic import load_checkpoint

    settings = TrainConfig(**config["training"])
    saved, model, producer = load_checkpoint(checkpoint, settings.device)
    manifest_hash = hashlib.sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest()
    if saved["data_manifest_sha256"] != manifest_hash:
        raise ValueError("Intervention dataset differs from checkpoint")
    if final and saved["diagnostic"]:
        raise ValueError("Diagnostic checkpoint cannot enter final intervention evidence")
    if final:
        forbidden = {
            seed_for("outer-learner", saved["seed"], t, i)
            for t in range(saved["config"].get("outer_iterations", 0))
            for i in range(saved["config"].get("outer_learners", 4))
        }
        forbidden.update(
            seed_for("development-consumer", i)
            for i in range(saved["config"].get("development_learners", 4))
        )
        forbidden.update(
            seed_for("reset-snapshot-consumer", i)
            for i in range(saved["config"].get("snapshot_learners", 2))
        )
        if set(config["learner_seeds"]) & forbidden:
            raise ValueError("Final intervention learners overlap training/development seeds")
    supports = saved.get("support_count", saved.get("config", {}).get("support_count", 1))
    fit = load_records(data_dir, "train_fit", supports)
    query = load_records(data_dir, "test_id" if final else "val_id", supports)
    return run_acquisition_interventions(
        producer,
        lambda: make_consumer(model),
        SymbolicAdapter(model.pad_id),
        fit,
        query,
        settings,
        output,
        conditions=config["conditions"],
        learner_seeds=config["learner_seeds"],
        extra_queries={"ood": load_records(data_dir, "test_ood", supports)}
        if final and "test_ood" in read_manifest(data_dir)["accepted_counts"]
        else None,
    )


def _physical_rows(
    producer,
    consumer,
    normalisation,
    declaration,
    split,
    *,
    device="cpu",
    execution_steps=5,
    privileged_oracle=False,
):
    from language_regularisation.data.manipulation.scenes import SceneSpec
    from language_regularisation.environments.manipulation import (
        PhysicsConfig,
        YAMEnvironment,
        render_exemplar,
    )
    from language_regularisation.evaluation.manipulation.rollouts import evaluate_policy

    if split not in {"val_id", "test_id", "test_ood", "ood_hard"}:
        raise ValueError("Physical intervention evaluation requires held-out scenes")
    physics = PhysicsConfig(**declaration["physics"])
    records = []
    for row in declaration["splits"][split]:
        scene = SceneSpec.from_dict(row["scene"])
        if scene.family_id in normalisation.training_families:
            raise ValueError("Physical query family overlaps fit allocation")
        exemplar = render_exemplar(scene.target, row["exemplar_seed"], physics.diameters)
        with YAMEnvironment(scene, physics) as world:
            outcome = evaluate_policy(
                world,
                producer,
                consumer,
                normalisation,
                exemplar,
                execution_steps,
                device,
                oracle_factors=scene.target.tuple if privileged_oracle else None,
            )
        records.append(
            {**outcome, "record_id": row["record_id"], "exemplar_seed": row["exemplar_seed"]}
        )
    return records


def physical_catalogue_coverage(
    producer, catalogue, declaration, split, *, device="cpu", privileged_oracle=False
):
    from language_regularisation.data.manipulation.scenes import SceneSpec
    from language_regularisation.environments.manipulation import render_exemplar

    recoder = WholeProgramRecoder(_catalogue_program(catalogue), 0)
    unknown = []
    total = 0
    with frozen_values(producer, detach=True):
        for row in declaration["splits"][split]:
            scene = SceneSpec.from_dict(row["scene"])
            if privileged_oracle:
                evidence = torch.tensor([scene.target.tuple], dtype=torch.long, device=device)
            else:
                rgb = render_exemplar(
                    scene.target, row["exemplar_seed"], declaration["physics"]["diameters"]
                )
                evidence = (
                    torch.as_tensor(np.array(rgb, copy=True), device=device)
                    .permute(2, 0, 1)
                    .float()[None]
                    / 255
                )
            known = recoder.covers(producer(evidence).validate())[0]
            total += 1
            if not known:
                unknown.append(row["record_id"])
    return {
        "covered": total - len(unknown),
        "total": total,
        "fraction": (total - len(unknown)) / total,
        "unknown_record_ids": unknown,
    }


def physical(checkpoint, manifest, training_directory, validation_directory, output, config):
    """Resident causal evaluation or fresh-consumer acquisition with closed-loop checks."""
    from language_regularisation.data.manipulation.manifests import load_manifest

    from .manipulation import _check_bindings, _corpora

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("kind") != "manipulation":
        raise ValueError("Physical interventions require a manipulation checkpoint")
    declaration = load_manifest(manifest)
    settings, pair, fit, _, val, norm, bindings = _corpora(
        saved["config"] | {"training": config.get("training", saved["config"]["training"])},
        training_directory,
        validation_directory,
        saved.get("representation"),
        evaluate=True,
    )
    _check_bindings(saved, bindings, norm)
    if declaration["sha256"] != saved["scene_manifest_sha256"]:
        raise ValueError("Intervention scene declaration differs")
    pair.producer.load_state_dict(saved["producer"])
    if module_hash(pair.producer) != saved["producer_hash"]:
        raise ValueError("Intervention producer hash mismatch")
    split = config.get("split", "val_id")
    mode = config.get("mode", "resident")
    if split not in {"val_id", "test_id", "test_ood", "ood_hard"}:
        raise ValueError("Physical interventions require held-out scenes")

    def rows(producer, consumer):
        return _physical_rows(
            producer,
            consumer,
            norm,
            declaration,
            split,
            device=settings.device,
            execution_steps=config.get("execution_steps", 5),
            privileged_oracle=pair.adapter.privileged_oracle,
        )

    if mode == "acquisition":
        if split != "val_id":
            source = saved["config"]
            forbidden = {
                seed_for("outer-learner", source.get("seed", 0), t, i)
                for t in range(source.get("outer_iterations", 0))
                for i in range(source.get("outer_learners", 4))
            }
            forbidden.update(
                seed_for(namespace, i)
                for namespace in ("development-consumer", "reset-snapshot-consumer")
                for i in range(
                    max(source.get("development_learners", 4), source.get("snapshot_learners", 2))
                )
            )
            if set(config["learner_seeds"]) & forbidden:
                raise ValueError(
                    "Final physical intervention learners overlap training/development seeds"
                )

        def evaluate_rollout(step, producer, consumer):
            records = rows(producer, consumer)
            return {
                "physical_success": sum(r["success"] for r in records) / len(records),
                "physical_trials": records,
                "physical_split": split,
            }

        return run_acquisition_interventions(
            pair.producer,
            pair.consumer_factory,
            pair.adapter,
            fit,
            val,
            settings,
            output,
            conditions=config["conditions"],
            learner_seeds=config["learner_seeds"],
            checkpoint_evaluator=evaluate_rollout,
        )
    if mode != "resident":
        raise ValueError("Physical intervention mode must be resident or acquisition")
    state = saved.get("consumer")
    expected_consumer_hash = saved.get("consumer_hash")
    if config.get("consumer_checkpoint"):
        acquired = torch.load(config["consumer_checkpoint"], map_location="cpu", weights_only=False)
        if acquired.get("kind") != "manipulation_consumer":
            raise ValueError("Structured manipulation consumer required")
        for key in (
            "producer_hash",
            "scene_manifest_sha256",
            "normalisation",
            "training_collection_sha256",
            "validation_collection_sha256",
        ):
            if acquired.get(key) != saved.get(key):
                raise ValueError("Acquired consumer intervention provenance differs")
        state = acquired["consumer"]
        expected_consumer_hash = acquired.get("consumer_hash")
    if state is None:
        raise ValueError("Resident intervention needs a resident or separately acquired consumer")
    pair.consumer.load_state_dict(state)
    if expected_consumer_hash is not None and module_hash(pair.consumer) != expected_consumer_hash:
        raise ValueError("Intervention consumer hash mismatch")
    out = new_run(output)
    source_hash = module_hash(pair.producer)
    consumer_hash = module_hash(pair.consumer)
    result = {
        "source_hash": source_hash,
        "consumer_hash": consumer_hash,
        "scene_manifest_sha256": declaration["sha256"],
        "split": split,
        "mode": "resident frozen-pair causal interventions",
        "conditions": {},
    }
    try:
        with FlopCounterMode(display=False) as counter:
            catalogue = collect_catalogue(
                pair.producer,
                pair.adapter,
                fit,
                batch_size=settings.query_batch_size,
                device=settings.device,
            )
            result["catalogue"] = catalogue
            coverage = physical_catalogue_coverage(
                pair.producer,
                catalogue,
                declaration,
                split,
                device=settings.device,
                privileged_oracle=pair.adapter.privileged_oracle,
            )
            result["physical_catalogue_coverage"] = coverage
            for condition in config["conditions"]:
                name = condition.get("name", condition["kind"])
                if name in result["conditions"]:
                    raise ValueError("Duplicate intervention name")
                recoded = FrozenRecodedProducer(pair.producer, catalogue, condition).to(
                    settings.device
                )
                record = {"declaration": recoded.declaration, "producer_hash": module_hash(recoded)}
                result["conditions"][name] = record
                if (
                    condition["kind"] == "whole_program"
                    and coverage["covered"] != coverage["total"]
                ):
                    record.update(status="uncovered_query_codes", coverage=coverage)
                    write_json(out / "interventions.json", result)
                    continue
                try:
                    trials = rows(recoded, pair.consumer)
                    record.update(
                        status="complete",
                        trials=trials,
                        success_rate=sum(x["success"] for x in trials) / len(trials),
                    )
                except ValueError as exc:
                    record.update(
                        status="uncovered_query_codes" if "catalogue" in str(exc) else "failed",
                        error=str(exc),
                    )
                write_json(out / "interventions.json", result)
        result["flops"] = int(counter.get_total_flops())
        if module_hash(pair.producer) != source_hash or module_hash(pair.consumer) != consumer_hash:
            raise RuntimeError("Frozen physical intervention mutated the pair")
        write_json(out / "interventions.json", result)
        write_json(
            out / "complete.json",
            {"status": "complete", "source_hash": source_hash, "consumer_hash": consumer_hash},
        )
        return result
    except Exception as exc:
        write_json(out / "failed.json", {"status": "failed", "error": repr(exc)})
        raise


def collect_factor_probes(
    producer,
    manifest,
    output,
    *,
    partition="val_id",
    renderings=4,
    seed=0,
    probe_path=None,
    training_families=None,
    device="cpu",
    renderer=None,
):
    """Collect augmented RGB views; freeze development slot interpretation before OOD.

    Factors are evaluator metadata. They only select the renderer object and are
    never passed to the learned producer. The default renderer is the actual
    full-frame MuJoCo exemplar renderer with fixed camera scale.
    """
    from language_regularisation.data.manipulation.manifests import load_manifest
    from language_regularisation.data.manipulation.scenes import SceneSpec
    from language_regularisation.environments.manipulation import render_exemplar

    declaration = load_manifest(manifest)
    out = new_run(output)
    before = module_hash(producer)
    if renderings < 2:
        raise ValueError("Augmentation invariance requires at least two renderings")
    if partition not in {"train_fit", "val_id", "test_id", "test_ood", "ood_hard"}:
        raise ValueError("Unknown probe partition")
    if partition not in {"train_fit", "val_id"} and probe_path is None:
        raise ValueError("Freeze a training/development factor probe before final evaluation")
    if partition == "train_fit" and training_families is None:
        raise ValueError("train_fit probe collection requires explicit fit families")
    renderer = renderer or render_exemplar
    try:
        rows = declaration["splits"]["train" if partition == "train_fit" else partition]
        if partition == "train_fit":
            rows = [r for r in rows if r["scene"]["family_id"] in set(training_families)]
        codes = []
        factors = []
        records = []
        alphabet = None
        with frozen_values(producer, detach=True), FlopCounterMode(display=False) as counter:
            for row in rows:
                scene = SceneSpec.from_dict(row["scene"])
                for view in range(renderings):
                    view_seed = seed_for("factor-probe-render", seed, row["record_id"], view)
                    rgb = np.asarray(
                        renderer(scene.target, view_seed, declaration["physics"]["diameters"])
                    )
                    if rgb.shape != (128, 128, 3) or rgb.dtype != np.uint8:
                        raise ValueError("Probe renderer must return full uint8 RGB128")
                    image = (
                        torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()[None].to(device) / 255
                    )
                    code = producer(image).validate()
                    if code.channel != "discrete" or not code.mask.all():
                        raise ValueError(
                            "Factor probes require fixed-length discrete exemplar codes"
                        )
                    alphabet = code.values.shape[-1]
                    ids = code.ids[0].cpu().tolist()
                    codes.append(ids)
                    factors.append(scene.target.tuple)
                    records.append(
                        {
                            "record_id": row["record_id"],
                            "family_id": scene.family_id,
                            "category": scene.target.tuple,
                            "rendering": view,
                            "exemplar_seed": view_seed,
                            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                            "code": ids,
                        }
                    )
        if not records:
            raise ValueError("Empty factor-probe allocation")
        if probe_path is None:
            probe = fit_factor_probe(codes, factors, alphabet=alphabet, partition=partition)
            fitted = {
                "probe": asdict(probe),
                "assignment": "one-to-one slots when slots >= factors; independently selected slots otherwise",
                "source_hash": before,
                "scene_manifest_sha256": declaration["sha256"],
                "alphabet": alphabet,
                "slots": len(codes[0]),
                "fit_record_ids": sorted({r["record_id"] for r in records}),
                "fit_records_sha256": hashlib.sha256(
                    json.dumps(records, sort_keys=True).encode()
                ).hexdigest(),
            }
            write_json(out / "probe.json", fitted)
        else:
            fitted = json.loads(Path(probe_path).read_text())
            if (
                fitted["source_hash"] != before
                or fitted["scene_manifest_sha256"] != declaration["sha256"]
            ):
                raise ValueError("Frozen factor-probe source or scene declaration differs")
            if (fitted["alphabet"], fitted["slots"]) != (alphabet, len(codes[0])):
                raise ValueError("Frozen factor-probe channel differs")
            if fitted["probe"]["training_partition"] not in {"train_fit", "val_id"}:
                raise ValueError("Probe was selected on final data")
            if partition not in {"train_fit", "val_id"} and set(fitted["fit_record_ids"]) & {
                r["record_id"] for r in records
            }:
                raise ValueError("Factor probe fitting and final record identities overlap")
            probe = FactorProbe(
                tuple(fitted["probe"]["slots"]),
                tuple(tuple(x) for x in fitted["probe"]["predictions"]),
                fitted["probe"]["training_partition"],
            )
        predictions = probe.predict(codes)
        target = np.asarray(factors)
        result = {
            "status": "complete",
            "source_hash": before,
            "scene_manifest_sha256": declaration["sha256"],
            "partition": partition,
            "renderings": renderings,
            "seed": seed,
            "records": records,
            "probe": fitted,
            "probe_file_sha256": hashlib.sha256(Path(probe_path).read_bytes()).hexdigest()
            if probe_path
            else None,
            "factor_accuracy": (predictions == target).mean(0).tolist(),
            "all_factor_accuracy": float((predictions == target).all(1).mean()),
            "code_diagnostics": category_code_diagnostics(codes, [str(tuple(f)) for f in factors]),
            "flops": int(counter.get_total_flops()),
            "interpretation": "Secondary evaluator-only factor diagnostics; not causal evidence for compositionality",
        }
        if module_hash(producer) != before:
            raise RuntimeError("Probe collection mutated producer")
        write_json(out / "complete.json", result)
        return result
    except Exception as exc:
        write_json(out / "failed.json", {"status": "failed", "error": repr(exc)})
        raise
