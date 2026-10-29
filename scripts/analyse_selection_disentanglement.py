"""Frozen hard-code semantics: unique-goal associations and fit-only factor probes."""

import argparse
import itertools
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.ontology import selection_categories
from experiments.object_selection.run import ROOT, producer, status
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, write_json

FACTORS = ["colour", "size", "shape"]
NAMES = [
    ["red", "blue", "yellow", "green"],
    ["35 mm", "45 mm", "55 mm", "65 mm"],
    ["sphere", "tetrahedron", "cube", "octahedron"],
]


def ontology_layout(manifest):
    ontology = manifest.get("ontology")
    categories = selection_categories("all", ontology)
    names = [ontology[f] for f in FACTORS] if ontology is not None else NAMES
    held_out = {c.tuple for c in selection_categories("ood", ontology)}
    return names, held_out, f"balanced_all{len(categories)}"


def symbol_palette(alphabet):
    """Preserve the original eight colours and support larger labelled alphabets."""
    if type(alphabet) is not int or alphabet < 2:
        raise ValueError("Alphabet must be an integer of at least two")
    palette = [
        "#7c3aed",
        "#0891b2",
        "#d97706",
        "#475569",
        "#dc2626",
        "#16a34a",
        "#db2777",
        "#4f46e5",
    ]
    palette.extend(f"hsl({((i - 8) * 137.508) % 360:.3f},65%,40%)" for i in range(8, alphabet))
    return palette[:alphabet]


def contingency(x, y):
    _, x = np.unique(x, return_inverse=True, axis=0)
    _, y = np.unique(y, return_inverse=True, axis=0)
    table = np.zeros((int(x.max()) + 1, int(y.max()) + 1), dtype=int)
    np.add.at(table, (x, y), 1)
    return table


def association(x, y):
    table = contingency(x, y)
    joint = table / table.sum()
    marginal = joint.sum(0)
    entropy = -np.sum(marginal[marginal > 0] * np.log2(marginal[marginal > 0]))
    independent = joint.sum(1)[:, None] * marginal[None, :]
    keep = joint > 0
    mi = np.sum(joint[keep] * np.log2(joint[keep] / independent[keep]))
    return {
        "mi_bits": float(mi),
        "fraction_factor_entropy": float(mi / entropy) if entropy else 0.0,
        "posthoc_majority_accuracy": float(table.max(1).sum() / table.sum()),
    }


def describe(codes, factors):
    assert codes.ndim == 2 and factors.shape == (len(codes), 3)
    by_category = defaultdict(Counter)
    for code, factor in zip(codes, factors):
        by_category[tuple(factor)][tuple(code)] += 1
    categories = []
    for f, counts in sorted(by_category.items()):
        modal = min(counts, key=lambda c: (-counts[c], c))
        categories.append(
            {
                "factors": list(map(int, f)),
                "modal_code": list(map(int, modal)),
                "views": sum(counts.values()),
                "modal_views": counts[modal],
                "codes": {" ".join(map(str, k)): v for k, v in sorted(counts.items())},
            }
        )
    slot = [
        {"slot": s + 1, "factor": name, **association(codes[:, s], factors[:, f])}
        for s in range(codes.shape[1])
        for f, name in enumerate(FACTORS)
    ]
    modal_pairs = []
    for left, right in itertools.combinations(categories, 2):
        changes = [f for f, (a, b) in enumerate(zip(left["factors"], right["factors"])) if a != b]
        if len(changes) == 1:
            modal_pairs.append(
                {
                    "factor": FACTORS[changes[0]],
                    "left": left["factors"],
                    "right": right["factors"],
                    "changed_slots": [
                        int(a != b) for a, b in zip(left["modal_code"], right["modal_code"])
                    ],
                }
            )
    sensitivity = []
    for f in FACTORS:
        selected = [r["changed_slots"] for r in modal_pairs if r["factor"] == f]
        if selected:
            arr = np.array(selected)
            sensitivity.append(
                {
                    "factor": f,
                    "pairs": len(selected),
                    "mean_slots_changed": float(arr.sum(1).mean()),
                    "fraction_unchanged": float((arr.sum(1) == 0).mean()),
                    "slot_change_probabilities": arr.mean(0).tolist(),
                }
            )
    return {
        "goal_images": len(codes),
        "categories": categories,
        "unique_codes": len(np.unique(codes, axis=0)),
        "single_code_categories": sum(len(c["codes"]) == 1 for c in categories),
        "category_modal_agreement": sum(c["modal_views"] for c in categories) / len(codes),
        "full_message_category_recovery_ceiling": association(codes, factors)[
            "posthoc_majority_accuracy"
        ],
        "full_message_factor_recovery_ceiling": {
            f: association(codes, factors[:, j])["posthoc_majority_accuracy"]
            for j, f in enumerate(FACTORS)
        },
        "slot_factor_associations": slot,
        "modal_one_factor_changes": sensitivity,
        "modal_pairs": modal_pairs,
    }


def fit_probes(codes, factors, alphabet, factor_levels=4):
    # Fixed ridge strength, no tuning on validation/OOD; symbols are one-hot, never ordinal.
    x = np.concatenate(
        [np.eye(alphabet)[codes].reshape(len(codes), -1), np.ones((len(codes), 1))], axis=1
    )
    y = np.eye(factor_levels)[factors].reshape(len(codes), -1)
    penalty = np.eye(x.shape[1]) * 1e-3
    penalty[-1, -1] = 0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    tables = np.zeros((codes.shape[1], alphabet, 3, factor_levels), dtype=int)
    lookup = defaultdict(lambda: np.zeros((3, factor_levels), dtype=int))
    for code, f in zip(codes, factors):
        for j in range(3):
            for s, symbol in enumerate(code):
                tables[s, symbol, j, f[j]] += 1
            lookup[tuple(code)][j, f[j]] += 1
    return weights, tables.argmax(-1), dict(lookup)


def apply_probes(codes, factors, alphabet, fitted):
    weights, tables, lookup = fitted
    x = np.concatenate(
        [np.eye(alphabet)[codes].reshape(len(codes), -1), np.ones((len(codes), 1))], axis=1
    )
    linear = (x @ weights).reshape(len(codes), 3, -1).argmax(-1)
    slot = tables[np.arange(codes.shape[1])[None, :], codes]
    known = np.array([tuple(c) in lookup for c in codes])
    exact = np.array(
        [lookup[tuple(c)].argmax(-1) if tuple(c) in lookup else [-1] * 3 for c in codes]
    )
    return {
        "linear_accuracy": dict(zip(FACTORS, (linear == factors).mean(0).tolist())),
        "linear_all_factors_accuracy": float((linear == factors).all(1).mean()),
        "slot_lookup_accuracy": (slot == factors[:, None, :]).mean(0).tolist(),
        "whole_code_lookup_coverage": float(known.mean()),
        "whole_code_lookup_accuracy_unknown_is_error": dict(
            zip(FACTORS, (exact == factors).mean(0).tolist())
        ),
    }, linear


def binary_pair_alignment(codes, factors):
    """Posthoc best assignment of disjoint bit pairs to the three four-valued factors."""
    assert codes.shape[1] >= 6 and np.all((codes == 0) | (codes == 1))
    pairs = list(itertools.combinations(range(codes.shape[1]), 2))
    rows = [
        {
            "slots": [i + 1 for i in pair],
            "factor": name,
            **association(codes[:, pair], factors[:, f]),
        }
        for pair in pairs
        for f, name in enumerate(FACTORS)
    ]
    scores = np.array([r["fraction_factor_entropy"] for r in rows]).reshape(len(pairs), 3)
    best, best_score = None, -1
    for selected in itertools.product(range(len(pairs)), repeat=3):
        if len({slot for j in selected for slot in pairs[j]}) != 6:
            continue
        score = sum(scores[j, f] for f, j in enumerate(selected))
        if score > best_score:
            best, best_score = selected, score
    assignment = [rows[3 * j + f] for f, j in enumerate(best)]
    return {
        "all_pair_associations": rows,
        "best_disjoint_assignment": assignment,
        "mean_factor_entropy_fraction": float(best_score / 3),
    }


def binary_pair_probes(fit_codes, fit_factors, evaluation):
    """Select pairs and majority decodings only on fit; never fit on evaluation labels."""
    fit = binary_pair_alignment(fit_codes, fit_factors)
    tables, pairs = [], []
    for f, row in enumerate(fit["best_disjoint_assignment"]):
        pair = [s - 1 for s in row["slots"]]
        key = fit_codes[:, pair[0]] * 2 + fit_codes[:, pair[1]]
        counts = np.zeros((4, 4), dtype=int)
        np.add.at(counts, (key, fit_factors[:, f]), 1)
        mapping = counts.argmax(1)
        mapping[counts.sum(1) == 0] = -1
        tables.append(mapping)
        pairs.append(pair)
    reports = {}
    for split, (codes, factors) in evaluation.items():
        prediction = np.stack(
            [tables[f][codes[:, p[0]] * 2 + codes[:, p[1]]] for f, p in enumerate(pairs)], axis=1
        )
        reports[split] = {
            "accuracy": dict(zip(FACTORS, (prediction == factors).mean(0).tolist())),
            "all_factors_accuracy": float((prediction == factors).all(1).mean()),
        }
    return {
        "fit_assignment": fit["best_disjoint_assignment"],
        "fit_mapping_tables": [a.tolist() for a in tables],
        "evaluations": reports,
    }


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    status(args.output, "verifying")
    checkpoint = args.run / "checkpoint.pt"
    initial_hash = digest(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert (
        saved["condition"] == "learned"
        and json.loads((args.run / "status.json").read_text())["stage"] == "complete"
    )
    assert digest(args.dataset / "complete.json") == saved["binding"]["dataset_complete_sha256"]
    for name, sha in saved["binding"]["sources"].items():
        assert digest(args.run / "sources" / name) == sha
    changed = [
        name for name, sha in saved["binding"]["sources"].items() if digest(ROOT / name) != sha
    ]
    assert set(changed) <= {"experiments/object_selection/continue_training.py"}
    current_sources = {name: digest(ROOT / name) for name in saved["binding"]["sources"]}
    write_json(
        args.output / "request.json",
        {
            "parent_run": str(args.run),
            "checkpoint_sha256": initial_hash,
            "sources": current_sources,
            "historical_sources": saved["binding"]["sources"],
            "historical_source_differences": changed,
            "script_sha256": digest(__file__),
            "dataset_complete_sha256": digest(args.dataset / "complete.json"),
            "probes_fit_partition": "train_fit",
            "ridge_penalty": 0.001,
            "scope": "Unique goal images; factor labels only for posthoc analysis; no task model updates; test-ID not inferred",
        },
    )
    shutil.copyfile(__file__, args.output / "analysis_source.py")
    p = producer("learned", saved["config"], saved["config"]["seed"], args.device)
    p.load_state_dict(saved["producer"])
    p.eval()
    assert module_hash(p) == saved["producer_hash"]
    data = load(args.dataset, final=True)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    names, held_out, combined_key = ontology_layout(manifest)
    category_count = len(selection_categories("all", manifest.get("ontology")))
    view_count = manifest["views"][2]
    assert view_count == manifest["views"][4]
    samples = {}
    descriptions = {}
    ordered = {}
    for split in ["train_fit", "val_id", "test_ood"]:
        status(args.output, "encoding", partition=split)
        records = data[split]
        unique = {}
        for i, row in enumerate(records.rows):
            key = row["goal"]
            if key in unique:
                assert records.rows[unique[key]]["factors"] == row["factors"]
            else:
                unique[key] = i
        indices = [unique[k] for k in sorted(unique)]
        ids = np.array(sorted(unique))
        factors = np.array([records.rows[i]["factors"] for i in indices])
        values = []
        with torch.inference_mode():
            for start in range(0, len(indices), 128):
                batch = records.batch(indices[start : start + 128], args.device)
                z = p(batch["goal"]).validate(hard=True)
                values.append(z.ids.cpu().numpy())
        codes = np.concatenate(values)
        assert all(
            np.array_equal(factors[j], data[split].rows[i]["factors"])
            for j, i in enumerate(indices)
        )
        samples[split] = (codes, factors, ids)
        np.savez_compressed(
            args.output / f"{split}-codes.npz", codes=codes, factors=factors, image_ids=ids
        )
        descriptions[split] = describe(codes, factors)
        mapping = dict(zip(ids.tolist(), codes.tolist()))
        ordered[split] = np.array([mapping[row["goal"]] for row in records.rows])
    combined = tuple(
        np.concatenate([samples[s][j] for s in ["val_id", "test_ood"]]) for j in range(3)
    )
    assert len(combined[0]) == view_count * category_count
    assert set(map(tuple, combined[1])) == {
        c.tuple for c in selection_categories("all", manifest.get("ontology"))
    }
    assert set(Counter(map(tuple, combined[1])).values()) == {view_count}
    descriptions[combined_key] = describe(combined[0], combined[1])
    alphabet = saved["config"]["alphabet"]
    fitted = fit_probes(*samples["train_fit"][:2], alphabet, factor_levels=len(names[0]))
    probes = {}
    for split, (codes, factors, ids) in samples.items():
        probes[split], predicted = apply_probes(codes, factors, alphabet, fitted)
        np.savez_compressed(
            args.output / f"{split}-probe-predictions.npz",
            image_ids=ids,
            factors=factors,
            predicted=predicted,
        )
    np.savez_compressed(
        args.output / "fit-only-probes.npz", linear_weights=fitted[0], slot_tables=fitted[1]
    )
    # Decoder-independent ceiling for this finite set with identical ordered board and code.
    floors = {}
    for split in ["val_id", "test_ood"]:
        groups = defaultdict(Counter)
        for row, code in zip(data[split].rows, ordered[split]):
            groups[(tuple(row["candidates"]), tuple(code))][row["target"]] += 1
        errors = sum(sum(counts.values()) - max(counts.values()) for counts in groups.values())
        floors[split] = {
            "records": len(data[split]),
            "unavoidable_errors_for_identical_board_and_code": errors,
            "accuracy_ceiling": 1 - errors / len(data[split]),
        }
    report = {
        "combined_description_key": combined_key,
        "ontology": manifest.get("ontology"),
        "slots": saved["config"]["slots"],
        "alphabet": alphabet,
        "producer_hash": saved["producer_hash"],
        "descriptions": descriptions,
        "fit_only_probes": probes,
        "board_code_ceilings": floors,
        "weights_updated": False,
        "test_id_evaluated": False,
        "caveats": f"Descriptive empirical associations and ceilings; fit-only probes test recoverability, not disentanglement. Modal differences are not nuisance-matched causal interventions. OOD has {len(held_out)} categories/{len(samples['test_ood'][0])} unique goal images. Combined analysis uses {view_count} views for each of {category_count} categories.",
    }
    if alphabet == 2 and len(names[0]) == 4:
        report["binary_pair_alignment_all64_posthoc"] = binary_pair_alignment(
            combined[0], combined[1]
        )
        report["binary_fit_pair_probes"] = binary_pair_probes(
            *samples["train_fit"][:2], {k: v[:2] for k, v in samples.items()}
        )
        report["binary_interpretation"] = (
            "One bit carries at most half of a balanced four-valued factor entropy; assess disjoint pairs. All64 pair selection is descriptive; probe pair selection and mapping use fit only."
        )
    write_json(args.output / "summary.json", report)
    plt = use_headless()
    fig, ax = plt.subplots(figsize=(6, 2 + 0.42 * saved["config"]["slots"]))
    associations = descriptions[combined_key]["slot_factor_associations"]
    matrix = np.array([r["fraction_factor_entropy"] for r in associations]).reshape(-1, 3)
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            f"{100 * value:.1f}%",
            ha="center",
            va="center",
            color="white" if value > 0.6 else "black",
        )
    ax.set_xticks(range(3), FACTORS)
    ax.set_yticks(range(len(matrix)), [f"Slot {i + 1}" for i in range(len(matrix))])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Fraction of factor entropy explained by one slot")
    fig.tight_layout()
    save_figure(
        fig,
        args.output / "slot-factor-information.pdf",
        title=f"Balanced {category_count}-category hard-code associations",
        data=associations,
    )
    fig.savefig(args.output / "slot-factor-information.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    palette = symbol_palette(alphabet)
    html = [
        '<!doctype html><meta charset="utf-8"><title>Discrete code factor map</title><style>body{font:15px system-ui;padding:24px;background:#f8fafc}table{border-collapse:collapse;background:white}td,th{padding:10px;border:1px solid #ddd}b{display:inline-block;padding:5px;margin:1px;color:white;border-radius:3px}.ood{background:#fff2cc}small{display:block;color:#555}</style>',
        f"<h1>{saved['config']['slots']}-slot discrete code: all {category_count} categories</h1><p>{view_count} unique goal views/category. Coloured symbols are arbitrary code IDs. Shading marks OOD categories. All observed codes and view counts are shown.</p>",
    ]
    cat = {tuple(c["factors"]): c for c in descriptions[combined_key]["categories"]}
    for colour in range(len(names[0])):
        html.append(
            f"<h2>{names[0][colour]}</h2><table><tr><th>Shape / size</th>"
            + "".join(f"<th>{n}</th>" for n in names[1])
            + "</tr>"
        )
        for shape in range(len(names[2])):
            html.append(f"<tr><th>{names[2][shape]}</th>")
            for size in range(len(names[1])):
                c = cat[colour, size, shape]
                ood = (colour, size, shape) in held_out
                html.append('<td class="ood">' if ood else "<td>")
                for code, n in c["codes"].items():
                    html.append(
                        "".join(
                            f'<b style="background:{palette[int(s)]}">{s}</b>' for s in code.split()
                        )
                        + f"<small>{n}/{view_count} views</small>"
                    )
                html.append("</td>")
            html.append("</tr>")
        html.append("</table>")
    (args.output / "class-code-grid.html").write_text("".join(html))
    assert module_hash(p) == saved["producer_hash"] and all(x.grad is None for x in p.parameters())
    assert digest(checkpoint) == initial_hash and digest(__file__) == digest(
        args.output / "analysis_source.py"
    )
    assert all(digest(ROOT / name) == sha for name, sha in current_sources.items())
    status(args.output, "complete", goal_images=sum(len(x[0]) for x in samples.values()))
    print(
        json.dumps(
            {"slots": report["slots"], "probes": probes, "board_code_ceilings": floors}, indent=2
        )
    )


if __name__ == "__main__":
    main()
