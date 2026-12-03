"""Explicitly exploratory controls for the completed three-language frozen analysis."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from experiments.object_selection.teachability import image_lookup
from language_regularisation.common.provenance import write_json


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    old, out = a.source, a.output
    cfg = read(old / "config.json")
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    rows = read(old / "edit-trials.json")
    b = read(out / "behaviour.json")
    labels = ["original", "meta32", "meta128"]
    seeds = cfg["consumer_seeds"]
    target = np.array([r["target"] for r in rows])
    cats = list(product(range(4), repeat=3))
    predictions = {
        label: {s: np.load(out / f"{label}-{s}-predictions.npz") for s in seeds} for label in labels
    }
    paired = {}
    for lab in labels[1:]:
        paired[lab] = {}
        for metric in ["raw_map", "null_adjusted_map", "fraction_target", "linear_minus_map"]:
            vals = {}
            for l in ["original", lab]:
                vals[l] = []
                for s in seeds:
                    v = b[l][str(s)]
                    raw = v["symbol_lookup__0"]["accuracy"]
                    null = np.mean([v[f"symbol_lookup__{j}"]["accuracy"] for j in range(1, 11)])
                    t = v["target_code__0"]["accuracy"]
                    linear = v["ridge_linear__0"]["accuracy"]
                    vals[l].append(
                        {
                            "raw_map": raw,
                            "null_adjusted_map": raw - null,
                            "fraction_target": raw / t,
                            "linear_minus_map": linear - raw,
                        }[metric]
                    )
            d = (np.array(vals[lab]) - vals["original"]) * 100
            paired[lab][metric] = {
                "seed_order": seeds,
                "paired_differences_pp": d.tolist(),
                "mean_pp": float(d.mean()),
            }
    write_json(out / "paired-editor-contrasts.json", paired)
    decomposition = {}
    for label in labels:
        decomposition[label] = {}
        for condition in ["primary", "null"]:
            values = []
            for seed in seeds:
                v = b[label][str(seed)]
                selected = (
                    [v["symbol_lookup__0"]]
                    if condition == "primary"
                    else [v[f"symbol_lookup__{j}"] for j in range(1, 11)]
                )
                values.append(
                    {
                        key: float(np.mean([r[key] for r in selected]))
                        for key in ["accuracy", "intended", "preserved"]
                    }
                )
            decomposition[label][condition] = {
                "per_seed": values,
                "mean": {
                    key: float(np.mean([r[key] for r in values]))
                    for key in ["accuracy", "intended", "preserved"]
                },
            }
    write_json(out / "map-decomposition.json", decomposition)
    per = {}
    safe = np.ones(64, dtype=bool)
    for label in labels:
        dist = np.load(out / f"{label}-information.npz")["distributions"]
        ambiguous = (dist > 0).sum(0) > 1
        ok = ~(dist[:, ambiguous] > 0).any(1)
        per[label] = int(ok.sum())
        safe &= ok
    mask = np.array(
        [
            safe[cats.index(tuple(r["source"]))] and safe[cats.index(tuple(r["factors"]))]
            for r in rows
        ]
    )
    subset = {
        "definition": "Both source and target categories have disjoint hard-code support from all other categories across all8test_oodgoalviews in all3languages. Posthoc diagnostic subset, no refitting.",
        "safe_categories_by_language": per,
        "shared_categories": [cats[i] for i in np.flatnonzero(safe)],
        "records": int(mask.sum()),
        "scores": {},
    }
    for l in labels:
        subset["scores"][l] = {}
        for kind in ["symbol_lookup", "ridge_linear", "overwrite_exact", "target_code"]:
            values = [
                float((predictions[l][s][kind + "__0"][mask] == target[mask]).mean()) for s in seeds
            ]
            subset["scores"][l][kind] = {"per_seed": values, "mean": float(np.mean(values))}
    write_json(out / "shared-noncollision-analysis.json", subset)
    competence = {
        "definition": "Posthoc per-D-seed intersection of trials answered correctly from actual target code by all3languages. No editor refitting. Controls observed target-code competence, not all collisions.",
        "seeds": {},
    }
    for s in seeds:
        mask = np.logical_and.reduce(
            [predictions[l][s]["target_code__0"] == target for l in labels]
        )
        result = {"records": int(mask.sum()), "conditions": {}}
        for l in labels:
            result["conditions"][l] = {
                k: float((predictions[l][s][k + "__0"][mask] == target[mask]).mean())
                for k in ["symbol_lookup", "ridge_linear", "overwrite_exact"]
            }
        competence["seeds"][str(s)] = result
    write_json(out / "shared-target-competence-analysis.json", competence)
    lookup = image_lookup(manifest)
    ids = [
        i
        for (split, role, _), vv in lookup.items()
        if split == "train_fit" and role == "goal"
        for i in vv
    ]
    unseen = {
        "definition": "Exploratory diagnostics: unseen edited whole codes relative to all training-goal codes; no refitting. Not a sealed code-OOD benchmark.",
        "conditions": {},
    }
    for l in labels:
        codes = np.load(old / f"{l}-codes.npy")
        seen = set(map(tuple, codes[ids]))
        variants = np.load(out / f"{l}-edited-codes.npz")
        unseen["conditions"][l] = {}
        for k in ["symbol_lookup", "ridge_linear"]:
            mask = np.array([tuple(z) not in seen for z in variants[k + "__0"]])
            acc = [
                float((predictions[l][s][k + "__0"][mask] == target[mask]).mean()) for s in seeds
            ]
            unseen["conditions"][l][k] = {
                "unseen_rows": int(mask.sum()),
                "fraction_unseen": float(mask.mean()),
                "unseen_accuracy_per_seed": acc,
                "mean_unseen_accuracy": float(np.mean(acc)),
            }
    write_json(out / "unseen-code-analysis.json", unseen)


if __name__ == "__main__":
    main()
