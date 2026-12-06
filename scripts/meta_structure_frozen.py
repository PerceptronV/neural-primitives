"""Information redistribution and capacity-controlled edit transfer for frozen languages."""

import argparse
import json
import shutil
import time
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.model import SelectionConsumer
from experiments.object_selection.teachability import image_lookup, is_ood, rewrite
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from scripts.run_shape_teachability import check_binding, evaluate_rows, extract_features

KINDS = (
    "overwrite_exact",
    "overwrite_hamming",
    "symbol_lookup",
    "slot_permutation",
    "ridge_linear",
    "whole_code_lookup",
)
LABELS = ("original", "meta32", "meta128")
NAMES = {
    "overwrite_exact": "Fixed overwrite",
    "overwrite_hamming": "Marginal overwrite",
    "symbol_lookup": "Symbol maps",
    "slot_permutation": "Slot permutations",
    "ridge_linear": "Linear cross-slot",
    "whole_code_lookup": "Whole-code memory",
}


def read(p):
    return json.loads(Path(p).read_text())


def onehot(x):
    return np.eye(4)[np.asarray(x, dtype=int)]


def entropy(prob):
    p = np.asarray(prob, dtype=float)
    return float(-(p[p > 0] * np.log2(p[p > 0])).sum())


def distributions(manifest, codes):
    lookup = image_lookup(manifest)
    cats = list(product(range(4), repeat=3))
    ids = [lookup["test_ood", "goal", cat] for cat in cats]
    # Same exact 64-category image bank for every language, regardless of original board roles.
    encode = np.array([64, 16, 4, 1])
    dist = np.zeros((64, 256))
    for i, ii in enumerate(ids):
        dist[i] = np.bincount(codes[ii] @ encode, minlength=256) / len(ii)
    marginal = dist.mean(0)
    hz = entropy(marginal)
    noise = np.mean([entropy(r) for r in dist])
    mi = hz - noise
    overlap = np.minimum(dist[:, None, :], dist[None, :, :]).sum(-1)
    cond = []
    for f in range(3):
        other = [i for i in range(3) if i != f]
        cmis = []
        tvs = []
        for context in product(range(4), repeat=2):
            ix = [i for i, cat in enumerate(cats) if tuple(cat[j] for j in other) == context]
            sub = dist[ix]
            cmis.append(entropy(sub.mean(0)) - np.mean([entropy(r) for r in sub]))
            tvs += [1 - overlap[ix[a], ix[b]] for a in range(4) for b in range(a + 1, 4)]
        cond.append(
            {
                "factor": f,
                "conditional_information_bits": float(np.mean(cmis)),
                "pair_distinguishability": float(np.mean(tvs)),
            }
        )
    ceiling = float(dist.max(0).sum() / 64)
    return (
        {
            "code_entropy_bits": hz,
            "view_variability_bits": float(noise),
            "category_information_bits": float(mi),
            "category_uncertainty_bits": float(6 - mi),
            "category_decoding_ceiling": ceiling,
            "observed_codes": int((marginal > 0).sum()),
            "factors": cond,
        },
        dist,
        overlap,
    )


def calibration_contexts(manifest, codes, rule):
    f, a, b = map(int, rule.split(":"))
    other = [i for i in range(3) if i != f]
    lookup = image_lookup(manifest)
    ss = []
    tt = []
    contexts = []
    for context in product(range(4), repeat=2):
        if sum(context) % 2:
            continue
        source = [0] * 3
        source[f] = a
        for j, v in zip(other, context):
            source[j] = v
        target = source.copy()
        target[f] = b
        source, target = tuple(source), tuple(target)
        if is_ood(source) or is_ood(target):
            continue
        ss.append(codes[lookup["train_fit", "goal", source]])
        tt.append(codes[lookup["train_fit", "goal", target]])
        contexts.append(context)
    return ss, tt, contexts


def fit_rule(kind, ss, tt):
    joint = np.zeros((4, 4, 4))
    for s, t in zip(ss, tt):
        joint += onehot(s).mean(0)[:, :, None] * onehot(t).mean(0)[:, None, :]
    if kind in ("overwrite_hamming", "symbol_lookup", "slot_permutation"):
        table = np.tile(np.arange(4), (4, 1))
        for slot in range(4):
            j = joint[slot]
            if kind == "overwrite_hamming":
                scores = j.sum(0)
                best = int(scores.argmax())
                if scores[best] > np.trace(j) + 1e-12:
                    table[slot, :] = best
            elif kind == "symbol_lookup":
                for val in range(4):
                    if j[val].sum() > 0:
                        winners = np.flatnonzero(j[val] >= j[val].max() - 1e-12)
                        table[slot, val] = val if val in winners else winners[0]
            else:
                opts = sorted(
                    permutations(range(4)), key=lambda p: (sum(i != v for i, v in enumerate(p)), p)
                )
                scores = [sum(j[i, v] for i, v in enumerate(p)) for p in opts]
                table[slot] = opts[int(np.argmax(scores))]
        return {"kind": kind, "table": table.tolist()}
    if kind == "ridge_linear":
        x = np.concatenate(ss)
        x = np.column_stack([onehot(x).reshape(len(x), 16), np.ones(len(x))])
        y = np.concatenate(
            [np.tile(onehot(t).mean(0).reshape(1, 16), (len(s), 1)) for s, t in zip(ss, tt)]
        )
        regulariser = np.eye(17)
        regulariser[-1, -1] = 0
        w = np.linalg.solve(x.T @ x + regulariser, x.T @ y)
        return {"kind": kind, "weights": w.tolist(), "ridge": 1.0}
    if kind == "whole_code_lookup":
        counts = defaultdict(Counter)
        for s, t in zip(ss, tt):
            tc = Counter(map(tuple, t))
            for z in s:
                for target, n in tc.items():
                    counts[tuple(z)][target] += n / len(t) / len(s)
        mapping = {
            ",".join(map(str, k)): list(map(int, min(v, key=lambda q: (-v[q], q))))
            for k, v in counts.items()
        }
        return {"kind": kind, "mapping": mapping, "unseen": "identity"}
    raise ValueError(kind)


def apply_rule(model, x):
    x = np.asarray(x)
    if model["kind"] == "overwrite_exact":
        return rewrite(x, model["rule"])
    if "table" in model:
        return np.asarray(model["table"])[np.arange(4)[None, :], x]
    if "weights" in model:
        a = np.column_stack([onehot(x).reshape(len(x), 16), np.ones(len(x))])
        return (a @ np.asarray(model["weights"])).reshape(-1, 4, 4).argmax(-1)
    return np.asarray([model["mapping"].get(",".join(map(str, z)), z) for z in x], dtype=int)


def prepare(source, out, seed=2026120307):
    check_binding(source)
    out.mkdir(parents=True, exist_ok=False)
    cfg = read(source / "config.json")
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    edits = read(source / "edit-trials.json")
    write_json(
        out / "request.json",
        {
            "source": str(source.resolve()),
            "source_prepared_sha256": digest(source / "prepared.json"),
            "seed": seed,
            "calibration": "train_fit goals; even contexts only",
            "evaluation": "existing odd-context edit trials",
            "families": KINDS,
            "shuffle_controls": 10,
            "fixed_overwrite_null": "historical matching-mask random overwrite",
            "other_nulls": "calibration target-context permutation, same marginal code distribution; no evaluation fitting",
        },
    )
    shutil.copy2(__file__, out / "source.py")
    results = {}
    for label in LABELS:
        codes = np.load(source / f"{label}-codes.npy")
        original = read(source / f"{label}-edit-rules.json")
        info, dist, overlap = distributions(manifest, codes)
        np.savez_compressed(out / f"{label}-information.npz", distributions=dist, overlap=overlap)
        models = {}
        generated = {}
        for rule in original:
            ss, tt, contexts = calibration_contexts(manifest, codes, rule)
            assert all(sum(c) % 2 == 0 for c in contexts)
            models[rule] = {}
            for kind in KINDS:
                primary = (
                    {"kind": kind, "rule": original[rule]["rule"]}
                    if kind == "overwrite_exact"
                    else fit_rule(kind, ss, tt)
                )
                models[rule][kind] = [primary]
                for j in range(10):
                    if kind == "overwrite_exact":
                        m = {"kind": kind, "rule": original[rule]["random"][j]}
                    else:
                        rng = np.random.default_rng(seed_for("meta-structure-null", seed, rule, j))
                        perm = rng.permutation(len(tt))
                        m = fit_rule(kind, ss, [tt[i] for i in perm])
                    models[rule][kind].append(m)
        for kind in KINDS:
            for j in range(11):
                key = f"{kind}__{j}"
                generated[key] = np.stack(
                    [
                        apply_rule(models[r["rule"]][kind][j], codes[r["goal"] : r["goal"] + 1])[0]
                        for r in edits
                    ]
                )
        generated["unchanged__0"] = codes[[r["goal"] for r in edits]]
        generated["target_code__0"] = codes[[r["target_goal"] for r in edits]]
        np.savez_compressed(out / f"{label}-edited-codes.npz", **generated)
        write_json(out / f"{label}-models.json", models)
        # Code fidelity uses all held-out target views; never fits/chooses a rule.
        lookup = image_lookup(manifest)
        fidelity = {}
        for key, z in generated.items():
            vals = []
            for r, zz in zip(edits, z):
                split = manifest["images"][r["target_goal"]]["id"].split("/")[0]
                target_codes = codes[lookup[split, "goal", tuple(r["factors"])]]
                vals.append(float((target_codes == zz).all(1).mean()))
            fidelity[key] = float(np.mean(vals))
        results[label] = {"information": info, "code_fidelity": fidelity}
    write_json(out / "structure.json", results)
    write_json(
        out / "preparation.json",
        {
            "complete": True,
            "source_sha256": digest(__file__),
            "files": {p.name: digest(p) for p in out.iterdir() if p.is_file()},
        },
    )


def execute(source, out, device):
    check_binding(source)
    for name, expected in read(out / "preparation.json")["files"].items():
        assert digest(out / name) == expected
    cfg = read(source / "config.json")
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    rows = read(source / "edit-trials.json")
    data = load(cfg["dataset"], device, final=True)
    bank = data["train_fit"].bank
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    all_factors = np.array([r["category"] for r in manifest["images"]])
    targets = np.array([r["factors"] for r in rows])
    f = np.array([r["factor"] for r in rows])
    cand = np.array([r["candidates"] for r in rows])
    target = np.array([r["target"] for r in rows])
    summary = {}
    started = time.time()
    for label in LABELS:
        codes = np.load(source / f"{label}-codes.npy")
        variants = np.load(out / f"{label}-edited-codes.npz")
        summary[label] = {}
        for seed in cfg["consumer_seeds"]:
            state = torch.load(
                source / "learners" / f"{label}-{seed}" / f"checkpoint-{cfg['updates']}.pt",
                map_location="cpu",
                weights_only=False,
            )
            c = SelectionConsumer("learned", 4, 4).to(device).eval()
            c.load_state_dict(state["consumer"])
            assert module_hash(c) == state["consumer_hash"]
            features = extract_features(c, bank, rows, device)
            report = {}
            arrays = {}
            for key in variants.files:
                pred, nll = evaluate_rows(c, features, rows, codes, device, variants[key])
                factors = all_factors[cand[np.arange(len(rows)), pred]]
                matched = factors == targets
                intended = matched[np.arange(len(rows)), f]
                matched[np.arange(len(rows)), f] = True
                preserved = matched.all(1)
                correct = pred == target
                assert np.array_equal(correct, intended & preserved)
                report[key] = {
                    "accuracy": float(correct.mean()),
                    "intended": float(intended.mean()),
                    "preserved": float(preserved.mean()),
                    "nll": float(nll.mean()),
                }
                arrays[key] = pred
            np.savez_compressed(out / f"{label}-{seed}-predictions.npz", **arrays)
            summary[label][str(seed)] = report
            write_json(out / "behaviour.json", summary)
            write_json(
                out / "status.json",
                {
                    "stage": "evaluating",
                    "label": label,
                    "seed": seed,
                    "pid": __import__("os").getpid(),
                    "elapsed_seconds": time.time() - started,
                },
            )
            del c, features
    write_json(out / "status.json", {"stage": "complete", "elapsed_seconds": time.time() - started})


def report(source, out):
    check_binding(source)
    for name, expected in read(out / "preparation.json")["files"].items():
        assert digest(out / name) == expected
    cfg = read(source / "config.json")
    structure = read(out / "structure.json")
    behaviour = read(out / "behaviour.json")
    rows = read(source / "edit-trials.json")
    target = np.array([r["target"] for r in rows])
    for label in LABELS:
        for seed in cfg["consumer_seeds"]:
            arrays = np.load(out / f"{label}-{seed}-predictions.npz")
            for key in arrays.files:
                assert (
                    float((arrays[key] == target).mean())
                    == behaviour[label][str(seed)][key]["accuracy"]
                )
    plt = use_headless()
    colours = ["#367ca5", "#bd5b37", "#4c8b75"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    data = []
    for i, label in enumerate(LABELS):
        d = structure[label]["information"]
        axes[0].bar(i, d["category_information_bits"], color=colours[i])
        axes[0].bar(
            i,
            d["view_variability_bits"],
            bottom=d["category_information_bits"],
            color=colours[i],
            alpha=0.3,
        )
        axes[1].bar(i, d["category_decoding_ceiling"] * 100, color=colours[i])
        vals = [x["conditional_information_bits"] for x in d["factors"]]
        axes[2].plot(["Colour", "Size", "Shape"], vals, "o-", label=label, color=colours[i])
        data += [
            {
                "condition": label,
                "measure": "category_information_bits",
                "value": d["category_information_bits"],
            },
            {
                "condition": label,
                "measure": "view_variability_bits",
                "value": d["view_variability_bits"],
            },
            {
                "condition": label,
                "measure": "category_decoding_ceiling_percent",
                "value": d["category_decoding_ceiling"] * 100,
            },
        ]
        data += [
            {
                "condition": label,
                "measure": "conditional_information_" + str(x["factor"]),
                "value": x["conditional_information_bits"],
            }
            for x in d["factors"]
        ]
    axes[0].set_title("Code information and view variability")
    axes[0].set_ylabel("Bits")
    axes[0].set_ylim(0, 8)
    axes[1].set_title("Category recovery from code alone")
    axes[1].set_ylabel("Finite ceiling (%)")
    axes[1].set_ylim(0, 100)
    for ax in axes[:2]:
        ax.set_xticks(range(3), LABELS)
    axes[2].set_title("Information given the other two factors")
    axes[2].set_ylabel("Conditional mutual information (bits)")
    axes[2].set_ylim(0, 2.05)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "information-structure.png", dpi=180)
    save_figure(
        fig,
        out / "information-structure",
        title="Meta-learning redistributes information: same64-category goal bank",
        data=data,
        close=True,
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    data = []
    for ax, label in zip(axes, LABELS):
        overlap = np.load(out / f"{label}-information.npz")["overlap"]
        np.fill_diagonal(overlap, 0)
        im = ax.imshow(overlap, vmin=0, vmax=1, cmap="magma")
        ax.set_title(label)
        ax.set_xlabel("Category")
        ax.set_ylabel("Category")
        for a, b in zip(*np.nonzero(overlap)):
            data.append(
                {
                    "condition": label,
                    "category_a": int(a),
                    "category_b": int(b),
                    "overlap": float(overlap[a, b]),
                }
            )
    fig.colorbar(im, ax=axes.tolist(), fraction=0.025, label="Shared code probability")
    fig.savefig(out / "code-overlap.png", dpi=180)
    save_figure(
        fig,
        out / "code-overlap",
        title="Different categories share hard codes; diagonal omitted",
        data=data,
        close=True,
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    data = []
    summaries = {}
    for ax, label in zip(axes, LABELS):
        means = []
        nulls = []
        stds = []
        nullstd = []
        summaries[label] = {}
        for kind in KINDS:
            values = (
                np.array(
                    [
                        behaviour[label][str(seed)][f"{kind}__0"]["accuracy"]
                        for seed in cfg["consumer_seeds"]
                    ]
                )
                * 100
            )
            null = (
                np.array(
                    [
                        np.mean(
                            [
                                behaviour[label][str(seed)][f"{kind}__{j}"]["accuracy"]
                                for j in range(1, 11)
                            ]
                        )
                        for seed in cfg["consumer_seeds"]
                    ]
                )
                * 100
            )
            means.append(values.mean())
            stds.append(values.std(ddof=1))
            nulls.append(null.mean())
            nullstd.append(null.std(ddof=1))
            summaries[label][kind] = {
                "accuracy_mean": float(values.mean()),
                "null_mean": float(null.mean()),
                "paired_delta_mean": float((values - null).mean()),
            }
            for seed, v, n in zip(cfg["consumer_seeds"], values, null):
                data += [
                    {
                        "condition": label,
                        "seed": seed,
                        "family": kind,
                        "accuracy_percent": v,
                        "null_percent": n,
                    }
                ]
        x = np.arange(len(KINDS))
        ax.errorbar(x, means, yerr=stds, fmt="o-", color="#367ca5", label="Fitted edit")
        ax.errorbar(x, nulls, yerr=nullstd, fmt="x--", color="#bd5b37", label="Calibration control")
        upper = (
            np.mean(
                [
                    behaviour[label][str(seed)]["target_code__0"]["accuracy"]
                    for seed in cfg["consumer_seeds"]
                ]
            )
            * 100
        )
        ax.axhline(upper, color="grey", ls=":", label="Actual target code")
        ax.set_xticks(x, [NAMES[k] for k in KINDS], rotation=35, ha="right")
        ax.set_ylim(0, 100)
        ax.set_title(label)
        ax.set_ylabel("Exact intended target (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "edit-transfer.png", dpi=180)
    save_figure(
        fig,
        out / "edit-transfer",
        title="Held-out contexts: expressive edits versus matched calibration controls",
        data=data,
        close=True,
    )
    write_json(
        out / "summary.json",
        {
            "structure": structure,
            "edit_transfer": summaries,
            "scope": "One inherited G seed, five fixed D seeds; supervised diagnostic editors do not establish internally represented operators",
        },
    )
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "all_prediction_counts_reconstructed": True,
            "workers": 15,
            "evaluation_records": len(rows),
            "source_sha256": digest(out / "source.py"),
        },
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("mode", choices=["prepare", "execute", "report"])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.mode == "prepare":
        prepare(a.source, a.output)
    elif a.mode == "execute":
        execute(a.source, a.output, a.device)
    else:
        report(a.source, a.output)


if __name__ == "__main__":
    main()
