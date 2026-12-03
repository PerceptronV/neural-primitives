"""Information-preserving whole-message relabelling for paired fresh-interpreter acquisition."""

import argparse
import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from experiments.object_selection.teachability import collision_report, fit_edits
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json
from scripts.meta_structure_frozen import distributions
from scripts.run_shape_teachability import check_binding

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def assert_only_binding_guard_changed(before, after):
    def stripped(text):
        tree = ast.parse(text)
        tree.body = [
            node
            for node in tree.body
            if not (isinstance(node, ast.FunctionDef) and node.name == "check_binding")
        ]
        return ast.dump(tree, include_attributes=False)

    if stripped(before) != stripped(after):
        raise RuntimeError("Scientific worker changed outside the binding guard")


def message_permutation(seed):
    return np.random.default_rng(seed).permutation(256)


def relabel(codes, permutation):
    codes = np.asarray(codes)
    permutation = np.asarray(permutation)
    if not np.array_equal(np.sort(permutation), np.arange(256)):
        raise ValueError("Not a whole-message bijection")
    valid = (codes >= 0).all(1)
    if not np.all(valid | (codes == -1).all(1)):
        raise ValueError("Mixed or invalid sentinel message")
    if np.any(codes[valid] >= 4):
        raise ValueError("Symbol outside the four-symbol alphabet")
    out = codes.copy()
    indices = codes[valid] @ np.array([64, 16, 4, 1])
    mapped = permutation[indices]
    out[valid] = np.column_stack(
        [(mapped // 64) % 4, (mapped // 16) % 4, (mapped // 4) % 4, mapped % 4]
    )
    return out


def prepare(protocol, out):
    spec = read(protocol)
    source = (ROOT / spec["source"]).resolve()
    base = check_binding(source)
    cfg = read(source / "config.json")
    actual_runtime = {
        "python_prefix": sys.prefix,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "numpy_version": np.__version__,
    }
    expected_runtime = cfg.get("runtime_identity", spec.get("runtime_identity"))
    if expected_runtime is None or any(expected_runtime[k] != v for k, v in actual_runtime.items()):
        raise RuntimeError("Explicit matching runtime required for control preparation")
    cfg["runtime_identity"] = expected_runtime
    for key in ["updates", "batch_size", "checkpoints", "consumer_seeds"]:
        assert cfg[key] == spec[key]
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    pairs = read(source / "bidirectional.json")
    edits = read(source / "edit-trials.json")
    out.mkdir(exist_ok=False, parents=True)
    shutil.copytree(source / "source", out / "source")
    for filename in ["meta_structure_bijection.py", "meta_structure_frozen.py"]:
        shutil.copy2(ROOT / "scripts" / filename, out / "source/scripts" / filename)
    bindings = dict(base["sources"])
    if spec.get("upgrade_binding_guard_only", False):
        previous = source / "source/scripts/run_shape_teachability.py"
        current = ROOT / "scripts/run_shape_teachability.py"
        assert_only_binding_guard_changed(previous.read_text(), current.read_text())
        shutil.copy2(current, out / "source/scripts/run_shape_teachability.py")
        bindings["scripts/run_shape_teachability.py"] = digest(current)
        write_json(
            out / "binding-guard-upgrade.json",
            {
                "scientific_ast_identical_excluding_check_binding": True,
                "previous_sha256": digest(previous),
                "guarded_sha256": digest(current),
                "reason": "Independent-parent source predates the runtime guard; neural worker, optimisation, evaluation and all other functions are AST-identical.",
            },
        )
    for filename in ["meta_structure_bijection.py", "meta_structure_frozen.py"]:
        bindings[f"scripts/{filename}"] = digest(out / "source/scripts" / filename)
    if "permutation_file" in spec:
        assert digest(spec["permutation_file"]) == spec["permutation_sha256"]
        permutation = np.asarray(read(spec["permutation_file"])["mapping"], dtype=np.int64)
        if permutation.shape != (256,) or not np.array_equal(np.sort(permutation), np.arange(256)):
            raise ValueError("Learnt assignment must be an exact256-message bijection")
    else:
        permutation = message_permutation(spec["permutation_seed"])
    suffix = spec.get("condition_suffix", "scrambled")
    inverse = np.argsort(permutation)
    write_json(
        out / "permutation.json",
        {
            "seed": spec["permutation_seed"],
            "mapping": permutation.tolist(),
            "inverse": inverse.tolist(),
            "domain": "All256four-slot/four-symbol messages",
            "chosen_without_labels": "permutation_file" not in spec,
            "chosen_without_semantic_factor_labels": True,
            "selection": spec["selection"],
        },
    )
    for name in ["bidirectional.json", "edit-trials.json"]:
        shutil.copy2(source / name, out / name)
    cfg = {
        **cfg,
        "experiment": spec["experiment"],
        "conditions": {
            f"{name}_{suffix}": {
                **cfg["conditions"][name],
                "base_condition": name,
                "post_generator_transform": "permutation.json",
            }
            for name in spec["base_conditions"]
        },
        "unscrambled_source": str(source),
        "unscrambled_prepared_sha256": digest(source / "prepared.json"),
        "scope": spec["scope"],
    }
    write_json(out / "config.json", cfg)
    write_json(out / "protocol.json", spec)
    conditions = {}
    invariance = {}
    for original in spec["base_conditions"]:
        label = original + "_" + suffix
        before = np.load(source / f"{original}-codes.npy")
        after = relabel(before, permutation)
        assert np.array_equal(relabel(after, inverse), before)
        np.save(out / f"{label}-codes.npy", after)
        reports = {}
        for name, rows in [
            ("old_id", manifest["splits"]["val_id"]),
            ("old_ood", manifest["splits"]["test_ood"]),
            ("bidirectional", pairs),
        ]:
            old = collision_report(rows, before)
            new = collision_report(rows, after)
            for key in [
                "records",
                "unique_codes",
                "conflict_groups",
                "unavoidable_errors",
                "ceiling",
            ]:
                assert old[key] == new[key], (original, name, key)
            write_json(out / f"{label}-{name}-collisions.json", new)
            reports[name] = {k: v for k, v in new.items() if k != "witnesses"}
        info_before, dist_before, _ = distributions(manifest, before)
        info_after, dist_after, _ = distributions(manifest, after)
        assert np.array_equal(dist_after[:, permutation], dist_before)
        for key in [
            "category_information_bits",
            "category_decoding_ceiling",
            "code_entropy_bits",
            "view_variability_bits",
        ]:
            assert abs(info_before[key] - info_after[key]) < 1e-12
        rules = fit_edits(manifest, after, cfg["protocol_seed"])
        for r in edits:
            assert list(r["context"]) not in rules[r["rule"]]["calibration_contexts"]
        write_json(out / f"{label}-edit-rules.json", rules)
        effective = hashlib.sha256(
            (
                base["conditions"][original]["producer_hash"] + digest(out / "permutation.json")
            ).encode()
        ).hexdigest()
        conditions[label] = {
            **base["conditions"][original],
            "collisions": reports,
            "historical_resident_id": None,
            "base_condition": original,
            "effective_interface_sha256": effective,
            "generator_is_unchanged": True,
            "post_generator_permutation_sha256": digest(out / "permutation.json"),
        }
        invariance[label] = {
            "inverse_recovers_every_cached_row": True,
            "category_distributions_are_exact_column_permutation": True,
            "before": info_before,
            "after": info_after,
            "all_board_collision_counts_identical": True,
        }
    all_codes = np.array(list(__import__("itertools").product(range(4), repeat=4)))
    mapped = relabel(all_codes, permutation)
    ix = np.triu_indices(256, 1)
    d0 = (all_codes[:, None] != all_codes[None]).sum(-1)[ix]
    d1 = (mapped[:, None] != mapped[None]).sum(-1)[ix]
    write_json(
        out / "invariance.json",
        {
            "passed": True,
            "conditions": invariance,
            "all_message_hamming_distance_pearson": float(np.corrcoef(d0, d1)[0, 1]),
            "seed_chosen_without_information_or_performance_scores": "permutation_file" not in spec,
            "training_only_meta_assignment": "permutation_file" in spec,
            "one_permutation_only": True,
        },
    )
    write_json(
        out / "prepared.json",
        {
            "conditions": conditions,
            "sources": bindings,
            "files": {p.name: digest(p) for p in out.iterdir() if p.is_file()},
            "bidirectional_records": len(pairs),
            "edit_records": len(edits),
            "test_id_evaluated": False,
            "interface_intervention": "fixed label-free whole-message bijection",
        },
    )
    write_json(out / "status.json", {"stage": "prepared", "training_launched": False})


def report(out):
    prepared = check_binding(out)
    cfg = read(out / "config.json")
    source = Path(cfg["unscrambled_source"])
    check_binding(source)
    assert digest(source / "prepared.json") == cfg["unscrambled_prepared_sha256"]
    assert read(out / "invariance.json")["passed"]
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    rows = {
        "old_id": manifest["splits"]["val_id"],
        "old_ood": manifest["splits"]["test_ood"],
        "bidirectional": read(out / "bidirectional.json"),
    }
    table = []
    summary = {}
    curves = {}
    evidence = {}
    for label, spec in cfg["conditions"].items():
        original = spec["base_condition"]
        curves[original] = {"original": [], "scrambled": []}
        for seed in cfg["consumer_seeds"]:
            a = source / "learners" / f"{original}-{seed}"
            b = out / "learners" / f"{label}-{seed}"
            sa, sb = read(a / "summary.json"), read(b / "summary.json")
            assert (
                sa["initial_consumer_hash"] == sb["initial_consumer_hash"]
                and sa["order_sha256"] == sb["order_sha256"]
            )
            assert (
                read(b / "status.json")["stage"] == "complete" and sb["updates"] == cfg["updates"]
            )
            checkpoint = torch.load(
                b / f"checkpoint-{cfg['updates']}.pt", map_location="cpu", weights_only=False
            )
            assert read(b / "request.json")["source_binding"] == digest(out / "prepared.json")
            assert checkpoint["producer_hash"] == prepared["conditions"][label]["producer_hash"]
            assert {int(v["step"]) for v in checkpoint["optimiser"]["state"].values()} == {
                cfg["updates"]
            }
            for condition, folder in [("original", a), ("scrambled", b)]:
                curve = read(folder / "curve.json")
                assert [r["updates"] for r in curve] == cfg["checkpoints"]
                curves[original][condition].append(curve)
                for r in curve:
                    arrays = np.load(folder / f"predictions-{r['updates']}.npz")
                    for split, rr in rows.items():
                        target = np.array([t["target"] for t in rr])
                        assert np.array_equal(target, arrays[split + "_target"])
                        assert (
                            float((arrays[split + "_predicted"] == target).mean())
                            == r[split]["accuracy"]
                        )
                        table.append(
                            {
                                "base_condition": original,
                                "interface": condition,
                                "consumer_seed": seed,
                                "updates": r["updates"],
                                "examples_seen": r["examples_seen"],
                                "evaluation": split,
                                "accuracy": r[split]["accuracy"],
                                "nll": r[split]["nll"],
                            }
                        )
            evidence[f"{label}-{seed}"] = {
                "same_initial_D": sa["initial_consumer_hash"],
                "same_training_order": sa["order_sha256"],
                "source_binding": digest(out / "prepared.json"),
            }
        summary[original] = {}
        for split in rows:
            values = {
                k: np.array([[r[split]["accuracy"] for r in c] for c in vv])
                for k, vv in curves[original].items()
            }
            delta = values["scrambled"] - values["original"]
            summary[original][split] = {
                "final_paired_differences": delta[:, -1].tolist(),
                "meta_horizon_paired_differences": delta[:, cfg["checkpoints"].index(32)].tolist(),
                "mean_final_difference": float(delta[:, -1].mean()),
            }
    plt = use_headless()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for row, original in enumerate(curves):
        for col, split in enumerate(rows):
            ax = axes[row, col]
            for name, colour, style in [
                ("original", "#367ca5", "-"),
                ("scrambled", "#bd5b37", "--"),
            ]:
                values = (
                    np.array([[r[split]["accuracy"] for r in c] for c in curves[original][name]])
                    * 100
                )
                xs = np.array(cfg["checkpoints"]) * cfg["batch_size"]
                ax.plot(xs, values.mean(0), style, color=colour, label=name)
                ax.fill_between(
                    xs,
                    values.mean(0) - values.std(0, ddof=1),
                    values.mean(0) + values.std(0, ddof=1),
                    alpha=0.15,
                    color=colour,
                )
            ax.set_title(f"{original}: {split}")
            ax.set_xscale("symlog", linthresh=128)
            ax.set_ylim(0, 100)
            ax.set_xlabel("Training examples seen")
            ax.set_ylabel("Accuracy (%)")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(out / "bijection-acquisition.png", dpi=180)
    save_figure(
        fig,
        out / "bijection-acquisition",
        title="Same information and collisions, different message geometry; one label-free bijection, three paired fresh interpreters",
        data=table,
        close=True,
    )
    write_json(out / "summary.json", summary)
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "paired_evidence": evidence,
            "invariance_sha256": digest(out / "invariance.json"),
            "source_sha256": digest(__file__),
            "scope": "One bijection and one inherited G parent, no randomisation replication",
        },
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("mode", choices=["prepare", "report"])
    ap.add_argument("--config", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.mode == "prepare":
        prepare(a.config, a.output)
    else:
        report(a.output)


if __name__ == "__main__":
    main()
