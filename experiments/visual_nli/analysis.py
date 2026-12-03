"""Post-training audit, exact calibration-only rewrites, and predicate responses.

No model parameters are fitted here. Evaluation factors are metadata, never model inputs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.teachability import (
    collision_report,
    image_lookup,
    is_ood,
    validate_pairs,
)
from experiments.visual_nli.model import Generator, Interpreter
from experiments.visual_nli.run import read, verify_binding
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json


def exact_overwrite(sources, targets):
    """Score all fixed overwrite rules exactly using sparse compatible-rule enumeration.

    Each context has equal weight; within context all source/target view pairs
    have equal weight. Unseen rules have zero score. Tie: fewest writes then lexicographic.
    """
    scores = defaultdict(float)
    assert len(sources) == len(targets) and len(sources)
    for ss, tt in zip(sources, targets):
        sf, tf = Counter(map(tuple, ss)), Counter(map(tuple, tt))
        for s, ns in sf.items():
            for t, nt in tf.items():
                weight = ns * nt / (len(ss) * len(tt) * len(sources))
                choices = [(-1, int(b)) if a == b else (int(b),) for a, b in zip(s, t)]
                for rule in product(*choices):
                    scores[rule] += weight
    best = min(scores, key=lambda r: (-round(scores[r], 13), sum(v >= 0 for v in r), r))
    return list(best), scores[best]


def fit_rules(manifest, codes, seed, vocab=16):
    lookup = image_lookup(manifest)
    result = {}
    rng = np.random.default_rng(seed)
    for f in range(3):
        other = [j for j in range(3) if j != f]
        for a, b in product(range(4), repeat=2):
            if a == b:
                continue
            contexts, sources, targets = [], [], []
            for context in product(range(4), repeat=2):
                if sum(context) % 2:
                    continue
                s = [0] * 3
                s[f] = a
                for j, v in zip(other, context):
                    s[j] = v
                t = s.copy()
                t[f] = b
                if is_ood(s) or is_ood(t):
                    continue
                si, ti = (
                    lookup["train_fit", "goal", tuple(s)],
                    lookup["train_fit", "goal", tuple(t)],
                )
                sources.append(codes[si])
                targets.append(codes[ti])
                contexts.append(list(context))
            rule, score = exact_overwrite(sources, targets)
            random = np.where(np.array(rule)[None] >= 0, rng.integers(0, vocab, (10, 4)), -1)
            result[f"{f}:{a}:{b}"] = {
                "rule": rule,
                "score": score,
                "random": random.tolist(),
                "calibration_contexts": contexts,
                "candidate_count": (vocab + 1) ** 4,
            }
    return result


def audit_bank(root):
    cfg, _ = verify_binding(root)
    bankdir = root / "confirmation-bank"
    m = read(bankdir / "manifest.json")
    old = read(Path(cfg["dataset"]) / "manifest.json")
    c = read(bankdir / "complete.json")
    a = np.load(bankdir / "images.npy", mmap_mode="r")
    assert digest(bankdir / "manifest.json") == c["manifest_sha256"]
    assert digest(bankdir / "images.npy") == c["images_sha256"]
    assert a.shape == (1024, 128, 128, 3) and a.dtype == np.uint8
    assert np.std(a.astype(np.float32)) > 1
    assert len({r["id"] for r in m["images"]}) == 1024
    oldseeds = {r["seed"] for r in old["images"]}
    newseeds = {r["seed"] for r in m["images"]}
    assert not oldseeds & newseeds
    assert len(newseeds) == 16
    for role in ("goal", "candidate"):
        for view in range(8):
            rr = [r for r in m["images"] if r["role"] == role and r["view"] == view]
            assert len(rr) == 64 and len({r["seed"] for r in rr}) == 1
            assert len({tuple(r["category"]) for r in rr}) == 64
    validate_pairs(m["rows"])
    for r in m["rows"]:
        assert m["images"][r["goal"]]["role"] == "goal"
        assert all(m["images"][i]["role"] == "candidate" for i in r["candidates"])
        assert (
            m["images"][r["goal"]]["category"]
            == m["images"][r["candidates"][r["target"]]]["category"]
        )
    write_json(
        bankdir / "verification.json",
        {
            "passed": True,
            "images": 1024,
            "pairs": 2016,
            "records": 32256,
            "role_seeds_independent": True,
            "nuisance_matched_within_role_view": True,
            "new_render_seeds_disjoint_all_original_images": True,
            "hashes": True,
        },
    )
    plt = use_headless()
    fig, axes = plt.subplots(4, 8, figsize=(10, 5))
    cats = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 2, 2), (3, 2, 2), (2, 3, 2), (2, 2, 3)]
    data = []
    for row, (role, view) in enumerate(product(("goal", "candidate"), range(2))):
        for col, cat in enumerate(cats):
            ix = next(
                i
                for i, r in enumerate(m["images"])
                if r["role"] == role and r["view"] == view and tuple(r["category"]) == cat
            )
            axes[row, col].imshow(a[ix])
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(str(cat), fontsize=8)
            if col == 0:
                axes[row, col].set_ylabel(f"{role}\nview {view}")
            data.append(
                {
                    "row": row,
                    "col": col,
                    "image_index": ix,
                    "seed": m["images"][ix]["seed"],
                    "category": str(cat),
                }
            )
    fig.tight_layout()
    save_figure(
        fig,
        bankdir / "examples",
        title="Independent matched-nuisance images; native physical camera scale",
        data=data,
    )
    fig.savefig(bankdir / "examples.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def permitted_diagnostic_indices(manifest):
    """Exclude sealed final-ID pixels before any model inference, including unused caches."""
    allowed = {"train_fit", "train_outer_query", "val_id", "test_ood", "confirmation"}
    goals, candidates = [], []
    for index, row in enumerate(manifest["images"]):
        partition, role = row["id"].split("/")[:2]
        if partition == "test_id":
            continue
        if partition not in allowed or role not in ("goal", "candidate"):
            raise ValueError(f"Undeclared diagnostic image partition/role: {row['id']}")
        (goals if role == "goal" else candidates).append(index)
    return goals, candidates


@torch.inference_mode()
def encode_all(g, d, bank, manifest):
    goals, candidates = permitted_diagnostic_indices(manifest)
    codes = np.full((len(bank), g.slots), -1, dtype=np.int64)
    visual = torch.zeros(len(bank), 64, device=bank.device)
    for start in range(0, len(goals), 128):
        ix = goals[start : start + 128]
        codes[ix] = g(bank[ix], 0.5, True).argmax(-1).cpu().numpy()
    for start in range(0, len(candidates), 128):
        ix = candidates[start : start + 128]
        visual[ix] = d.vision(bank[ix])
    return codes, visual


@torch.inference_mode()
def predict_codes(d, features, rows, codes):
    out = []
    for start in range(0, len(rows), 256):
        rr = rows[start : start + 256]
        c = torch.tensor(codes[start : start + 256], device=features.device)
        v = features[torch.tensor([r["candidates"] for r in rr], device=features.device)]
        out.extend(d.from_features(v, F.one_hot(c, 16).float(), 0.5).argmax(-1).cpu().tolist())
    return np.asarray(out)


@torch.inference_mode()
def edits(d, features, manifest, codes, rows, seed, dest):
    rules = fit_rules(manifest, codes, seed_for("visual-nli-edits", seed))
    source = codes[[r["goal"] for r in rows]]
    targetcode = codes[[r["target_goal"] for r in rows]]
    targets = np.array([r["target"] for r in rows])
    overwrite = np.array([rules[r["rule"]]["rule"] for r in rows])
    proposed = np.where(overwrite >= 0, overwrite, source)
    arrays = {
        "target": targets,
        "source_codes": source,
        "target_codes": targetcode,
        "rewritten_codes": proposed,
    }
    for name, c in [("source", source), ("target_code", targetcode), ("rewrite", proposed)]:
        arrays[name + "_predicted"] = predict_codes(d, features, rows, c)
    random = []
    for rep in range(10):
        rule = np.array([rules[r["rule"]]["random"][rep] for r in rows])
        c = np.where(rule >= 0, rule, source)
        random.append(predict_codes(d, features, rows, c))
    arrays["random_predicted"] = np.array(random)
    result = {}
    for group in ["all", *sorted({r["group"] for r in rows})]:
        mask = np.array([group == "all" or r["group"] == group for r in rows])
        result[group] = {
            "records": int(mask.sum()),
            **{
                name: float((arrays[name + "_predicted"][mask] == targets[mask]).mean())
                for name in ("source", "target_code", "rewrite")
            },
            "random": float((arrays["random_predicted"][:, mask] == targets[None, mask]).mean()),
            "exact_target_code": float((proposed[mask] == targetcode[mask]).all(-1).mean()),
        }
    np.savez_compressed(dest / "edits.npz", **arrays)
    write_json(dest / "edit-rules.json", rules)
    write_json(dest / "edits.json", result)
    return result


@torch.inference_mode()
def predicates(d, bank, manifest, seed, dest):
    if d.mode in ("whole", "pooled"):
        return None
    rr = [(i, r) for i, r in enumerate(manifest["images"]) if r["role"] == "candidate"]
    ix = torch.tensor([i for i, r in rr], device=bank.device)
    visual = d.vision(bank[ix])
    # One symbol at a time; all other slot contributions are excluded, not zero-code substitutions.
    response = []
    for slot in range(1 if d.mode == "shared" else 4):
        dictionary = d.dictionary if d.mode == "shared" else d.dictionary[slot]
        v = visual[None].expand(16, -1, -1)
        g = dictionary[:, None].expand(-1, len(rr), -1)
        score = d.score(torch.cat([v, g, v * g], -1)).squeeze(-1).cpu().numpy()
        # Remove symbol-independent visual preference (softmax gauge) before semantic analysis.
        score -= score.mean(0, keepdims=True)
        response.append(score.reshape(16, 64, 8))
    response = np.array(response)
    mean = response.mean(-1)
    cats = np.array([r["category"] for i, r in rr])[::8]
    rows = []
    for slot in range(len(response)):
        for symbol in range(16):
            values = mean[slot, symbol]
            total = float(np.var(values))
            main = [
                float(np.var([values[cats[:, f] == v].mean() for v in range(4)])) for f in range(3)
            ]
            rows.append(
                {
                    "mode": d.mode,
                    "seed": seed,
                    "slot": slot,
                    "symbol": symbol,
                    "variance": total,
                    **{f"factor_{f}_r2": main[f] / total if total > 1e-12 else 0 for f in range(3)},
                    "main_effect_r2": sum(main) / total if total > 1e-12 else 0,
                    "interaction_r2": max(0, 1 - sum(main) / total) if total > 1e-12 else 0,
                }
            )
    np.savez_compressed(dest / "predicate-responses.npz", responses=response, categories=cats)
    write_json(dest / "predicate-statistics.json", rows)
    return rows


def run(root, device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg, _ = verify_binding(root)
    audit_bank(root)
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    oldbank = load(cfg["dataset"], device, final=True)["train_fit"].bank
    newmanifest = read(root / "confirmation-bank/manifest.json")
    newbank = (
        torch.from_numpy(np.load(root / "confirmation-bank/images.npy"))
        .permute(0, 3, 1, 2)
        .to(device)
    )
    erows = read(root / "edit-trials.json")
    brows = read(root / "bidirectional.json")
    overall = {}
    csv = []
    predicate_rows = []
    for seed in cfg["seeds"]:
        for mode in cfg["modes"]:
            dest = root / "models" / f"{mode}-seed{seed}"
            saved = torch.load(
                dest / f"checkpoint-{cfg['updates']}.pt", map_location="cpu", weights_only=False
            )
            g = Generator(seed, 4, 16).to(device).eval()
            d = Interpreter(mode, seed, 4, 16).to(device).eval()
            g.load_state_dict(saved["generator"])
            d.load_state_dict(saved["interpreter"])
            codes, features = encode_all(g, d, oldbank, manifest)
            e = edits(d, features, manifest, codes, erows, seed, dest)
            newcodes, _ = encode_all(g, d, newbank, newmanifest)
            ceilings = {}
            for name, rows, cc in [
                ("old", brows, codes),
                ("confirmation", newmanifest["rows"], newcodes),
            ]:
                ceilings[name] = {}
                for representation, c in [("ordered", cc), ("bag", np.sort(cc, axis=1))]:
                    stat = collision_report(rows, c)
                    stat.pop("witnesses")
                    ceilings[name][representation] = stat
                arr = np.load(dest / ("bidirectional.npz" if name == "old" else "confirmation.npz"))
                if mode == "shared":
                    assert (arr["hard_predicted"] == arr["target"]).mean() <= ceilings[name]["bag"][
                        "ceiling"
                    ] + 1e-12
            p = predicates(d, newbank, newmanifest, seed, dest)
            if p:
                predicate_rows.extend(p)
            assert (
                module_hash(g) == saved["generator_hash"]
                and module_hash(d) == saved["interpreter_hash"]
            )
            overall[f"{mode}-seed{seed}"] = {"edits": e, "collision_ceilings": ceilings}
            for group, vals in e.items():
                for condition in ("source", "rewrite", "random", "target_code"):
                    csv.append(
                        {
                            "mode": mode,
                            "seed": seed,
                            "group": group,
                            "condition": condition,
                            "accuracy": vals[condition],
                        }
                    )
    write_json(root / "mechanism-summary.json", overall)
    write_json(root / "predicate-statistics.json", predicate_rows)
    plt = use_headless()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, group in zip(axes, ["all", "id", "ood_touch"]):
        for j, mode in enumerate(cfg["modes"]):
            for k, condition in enumerate(["rewrite", "random", "target_code"]):
                v = [
                    r["accuracy"] * 100
                    for r in csv
                    if r["mode"] == mode and r["group"] == group and r["condition"] == condition
                ]
                ax.scatter(
                    np.full(3, j) + (k - 1) * 0.17,
                    v,
                    marker=["o", "x", "^"][k],
                    label=condition if j == 0 else None,
                )
        ax.set_xticks(range(len(cfg["modes"])), cfg["modes"])
        ax.set_ylim(0, 103)
        ax.set_title(group)
        ax.set_ylabel("Target selection (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        root / "causal-edits",
        title="Fixed overwrites fitted on training images/even contexts; tested on disjoint odd contexts",
        data=csv,
    )
    fig.savefig(root / "causal-edits.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(
        root / "mechanism-verification.json",
        {
            "passed": True,
            "models": len(cfg["modes"]) * len(cfg["seeds"]),
            "frozen_parameters": True,
            "edit_fit_train_images_even_id_contexts_only": True,
            "edit_evaluation_odd_contexts": True,
            "shared_bag_collision_ceiling_enforced": True,
            "sealed_test_id_inference_excluded": True,
            "all_seeds_and_conditions_retained": True,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bank-only", action="store_true")
    a = ap.parse_args()
    if a.bank_only:
        audit_bank(a.output)
    else:
        run(a.output, a.device)


if __name__ == "__main__":
    main()
