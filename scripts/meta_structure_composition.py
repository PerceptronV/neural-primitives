"""Exploratory, analysis-supervised composition of two held-context local symbol maps."""

import argparse
import json
import shutil
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.model import SelectionConsumer
from experiments.object_selection.teachability import code_program, image_lookup
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, write_json
from scripts.meta_structure_frozen import apply_rule
from scripts.run_shape_teachability import check_binding, extract_features


def read(p):
    return json.loads(Path(p).read_text())


@torch.inference_mode()
def board_logits(consumer, features, candidates, codes):
    visual = features[candidates]
    goal = consumer.goal(F.one_hot(codes.long(), 4).float().flatten(1))[:, None]
    goal = goal.expand(-1, candidates.shape[1], -1)
    return consumer.score(torch.cat((visual, goal, visual * goal), -1)).squeeze(-1)


@torch.inference_mode()
def evaluate_board(consumer, features, rows, codes, device):
    candidates = torch.tensor([r["candidates"] for r in rows], device=device)
    target = torch.tensor([r["target"] for r in rows], device=device)
    scores = board_logits(consumer, features, candidates, torch.as_tensor(codes, device=device))
    assert torch.isfinite(scores).all()
    return scores.argmax(-1).cpu().numpy(), F.cross_entropy(
        scores, target, reduction="none"
    ).cpu().numpy()


def transformations():
    result = []
    for source in product(range(4), repeat=3):
        for fa, fb in combinations(range(3), 2):
            for va, vb in product(range(4), repeat=2):
                if va == source[fa] or vb == source[fb]:
                    continue
                ma = list(source)
                ma[fa] = va
                mb = list(source)
                mb[fb] = vb
                target = ma.copy()
                target[fb] = vb
                contexts = [
                    (f, tuple(cat[i] for i in range(3) if i != f))
                    for f, cat in [(fa, source), (fa, mb), (fb, source), (fb, ma)]
                ]
                if not all(sum(c) % 2 == 1 for _, c in contexts):
                    continue
                result.append(
                    {
                        "source": source,
                        "factors": target,
                        "factor_a": fa,
                        "factor_b": fb,
                        "untouched_factor": 3 - fa - fb,
                        "rule_a": f"{fa}:{source[fa]}:{va}",
                        "rule_b": f"{fb}:{source[fb]}:{vb}",
                        "contexts_in_both_orders": contexts,
                    }
                )
    return result


def prepare(edit_source, out):
    request = read(edit_source / "request.json")
    source = Path(request["source"])
    check_binding(source)
    for name, sha in read(edit_source / "preparation.json")["files"].items():
        assert digest(edit_source / name) == sha
    assert read(edit_source / "verification.json")["passed"]
    cfg = read(source / "config.json")
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    lookup = image_lookup(manifest)
    cats = list(product(range(4), repeat=3))
    trans = transformations()
    assert len(trans) == 48
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, out / "source.py")
    rows = []
    for t in trans:
        for view in range(8):
            rows.append(
                {
                    **t,
                    "id": f"compose/{t['source']}/{t['rule_a']}/{t['rule_b']}/{view}",
                    "goal": lookup["test_ood", "goal", tuple(t["source"])][view],
                    "target_goal": lookup["test_ood", "goal", tuple(t["factors"])][view],
                    "candidates": [lookup["test_ood", "candidate", cat][view] for cat in cats],
                    "target": cats.index(tuple(t["factors"])),
                }
            )
    assert len(rows) == 384 and len({r["id"] for r in rows}) == len(rows)
    write_json(out / "trials.json", rows)
    write_json(
        out / "request.json",
        {
            "source": str(source.resolve()),
            "edit_source": str(edit_source.resolve()),
            "source_prepared_sha256": digest(source / "prepared.json"),
            "edit_preparation_sha256": digest(edit_source / "preparation.json"),
            "editor": "per-slot symbol_lookup",
            "transformations": 48,
            "orders": 2,
            "rendered_inputs": 384,
            "ordered_evaluations_per_variant": 768,
            "board_categories": 64,
            "scope": "Exploratory, analysis-supervised editors; no neural retraining; both orders use only odd contexts absent from calibration. Distinct orderings are not independent transformations.",
        },
    )
    for label in cfg["conditions"]:
        codes = np.load(source / f"{label}-codes.npy")
        models = read(edit_source / f"{label}-models.json")
        z = codes[[r["goal"] for r in rows]]
        arrays = {"source": z, "target_code": codes[[r["target_goal"] for r in rows]]}
        for j in range(11):
            forward = []
            reverse = []
            for row, zz in zip(rows, z):
                ta = models[row["rule_a"]]["symbol_lookup"][j]
                tb = models[row["rule_b"]]["symbol_lookup"][j]
                forward.append(apply_rule(tb, apply_rule(ta, zz[None]))[0])
                reverse.append(apply_rule(ta, apply_rule(tb, zz[None]))[0])
            arrays[f"forward_{j}"] = np.asarray(forward)
            arrays[f"reverse_{j}"] = np.asarray(reverse)
        np.savez_compressed(out / f"{label}-codes.npz", **arrays)
    write_json(
        out / "preparation.json",
        {"files": {p.name: digest(p) for p in out.iterdir() if p.is_file()}, "complete": True},
    )


def execute(out, device):
    request = read(out / "request.json")
    source = Path(request["source"])
    cfg = read(source / "config.json")
    check_binding(source)
    for name, sha in read(out / "preparation.json")["files"].items():
        assert digest(out / name) == sha
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = load(cfg["dataset"], device, final=True)
    bank = data["train_fit"].bank
    rows = read(out / "trials.json")
    target = np.array([r["target"] for r in rows])
    cats = np.array(list(product(range(4), repeat=3)))
    wanted = np.array([r["factors"] for r in rows])
    untouched = np.array([r["untouched_factor"] for r in rows])
    summary = {}
    for label in cfg["conditions"]:
        variants = np.load(out / f"{label}-codes.npz")
        summary[label] = {}
        for seed in cfg["consumer_seeds"]:
            ck = torch.load(
                source / "learners" / f"{label}-{seed}" / f"checkpoint-{cfg['updates']}.pt",
                map_location="cpu",
                weights_only=False,
            )
            c = SelectionConsumer("learned", 4, 4).to(device).eval()
            c.load_state_dict(ck["consumer"])
            assert module_hash(c) == ck["consumer_hash"]
            features = extract_features(c, bank, rows, device)
            check_candidates = torch.tensor([r["candidates"] for r in rows[:2]], device=device)
            check_codes = torch.as_tensor(variants["forward_0"][:2], device=device)
            with torch.inference_mode():
                direct = c(bank[check_candidates], code_program(check_codes))
                cached = board_logits(c, features, check_candidates, check_codes)
            torch.testing.assert_close(direct, cached, rtol=1e-5, atol=1e-6)
            arr = {}
            metrics = {}
            for key in variants.files:
                pred, nll = evaluate_board(c, features, rows, variants[key], device)
                arr[key] = pred
                matched = cats[pred] == wanted
                preserved = matched[np.arange(len(rows)), untouched]
                matched[np.arange(len(rows)), untouched] = True
                requested = matched.all(1)
                exact = pred == target
                assert np.array_equal(exact, preserved & requested)
                metrics[key] = {
                    "accuracy": float(exact.mean()),
                    "requested_both": float(requested.mean()),
                    "untouched_preserved": float(preserved.mean()),
                    "nll": float(nll.mean()),
                }
            metrics["commutation"] = {
                str(j): {
                    "codes_equal": float(
                        (variants[f"forward_{j}"] == variants[f"reverse_{j}"]).all(1).mean()
                    ),
                    "behaviour_equal": float((arr[f"forward_{j}"] == arr[f"reverse_{j}"]).mean()),
                    "both_orders_correct": float(
                        ((arr[f"forward_{j}"] == target) & (arr[f"reverse_{j}"] == target)).mean()
                    ),
                }
                for j in range(11)
            }
            assert module_hash(c) == ck["consumer_hash"]
            np.savez_compressed(out / f"{label}-{seed}-predictions.npz", **arr)
            summary[label][str(seed)] = metrics
            write_json(out / "behaviour.json", summary)
            write_json(
                out / "status.json", {"stage": "evaluating", "condition": label, "seed": seed}
            )
            del c, features
    write_json(out / "status.json", {"stage": "complete"})


def report(out):
    assert read(out / "status.json")["stage"] == "complete"
    for name, sha in read(out / "preparation.json")["files"].items():
        assert digest(out / name) == sha
    b = read(out / "behaviour.json")
    rows = read(out / "trials.json")
    target = np.array([r["target"] for r in rows])
    labels = ["original", *sorted(k for k in b if k != "original")]
    if set(labels) == {"original", "meta32", "meta128"}:
        labels = ["original", "meta32", "meta128"]
    table = []
    summary = {}
    for label in labels:
        summary[label] = {}
        for seed in sorted(b[label], key=int):
            pred = np.load(out / f"{label}-{seed}-predictions.npz")
            for key in pred.files:
                assert float((pred[key] == target).mean()) == b[label][seed][key]["accuracy"]
            v = b[label][seed]
            for condition, indices in [("fitted", [0]), ("matched_shuffle", list(range(1, 11)))]:
                for metric in ["accuracy", "requested_both", "untouched_preserved"]:
                    value = float(
                        np.mean(
                            [
                                v[f"{order}_{j}"][metric]
                                for j in indices
                                for order in ["forward", "reverse"]
                            ]
                        )
                    )
                    table.append(
                        {
                            "condition": label,
                            "consumer_seed": int(seed),
                            "intervention": condition,
                            "metric": metric,
                            "value": value,
                        }
                    )
                for metric in ["codes_equal", "behaviour_equal", "both_orders_correct"]:
                    table.append(
                        {
                            "condition": label,
                            "consumer_seed": int(seed),
                            "intervention": condition,
                            "metric": metric,
                            "value": float(
                                np.mean([v["commutation"][str(j)][metric] for j in indices])
                            ),
                        }
                    )
            table.append(
                {
                    "condition": label,
                    "consumer_seed": int(seed),
                    "intervention": "actual_target_code",
                    "metric": "accuracy",
                    "value": v["target_code"]["accuracy"],
                }
            )
        for condition in ["fitted", "matched_shuffle", "actual_target_code"]:
            summary[label][condition] = {
                metric: float(
                    np.mean(
                        [
                            r["value"]
                            for r in table
                            if r["condition"] == label
                            and r["intervention"] == condition
                            and r["metric"] == metric
                        ]
                    )
                )
                for metric in {
                    r["metric"]
                    for r in table
                    if r["condition"] == label and r["intervention"] == condition
                }
            }
    plt = use_headless()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, title in zip(
        axes,
        ["accuracy", "untouched_preserved", "both_orders_correct"],
        [
            "Full target: mean over both orders",
            "Untouched third factor preserved",
            "Full target correct in both orders",
        ],
    ):
        for intervention, offset, colour, name in [
            ("fitted", -0.16, "#367ca5", "Fitted maps"),
            ("matched_shuffle", 0.16, "#bd5b37", "Matched shuffled maps"),
        ]:
            for i, label in enumerate(labels):
                values = [
                    r["value"] * 100
                    for r in table
                    if r["condition"] == label
                    and r["metric"] == metric
                    and r["intervention"] == intervention
                ]
                ax.bar(
                    i + offset,
                    np.mean(values),
                    width=0.28,
                    color=colour,
                    alpha=0.7,
                    label=name if i == 0 else None,
                )
                ax.scatter(np.full(len(values), i + offset), values, color="black", s=9)
        if metric == "accuracy":
            ax.plot(
                np.arange(len(labels)),
                [summary[l]["actual_target_code"]["accuracy"] * 100 for l in labels],
                "k--",
                label="Actual target code",
            )
        ax.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "composition.png", dpi=180)
    save_figure(
        fig,
        out / "composition",
        title="Exploratory supervised editors: 48 transformations ×8views; both orders held outside calibration; 64-way boards",
        data=table,
        close=True,
    )
    write_json(out / "summary.json", summary)
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "counts_reconstructed": True,
            "calibration_contexts_excluded_in_both_orders": all(
                sum(c) % 2 == 1 for r in rows for _, c in r["contexts_in_both_orders"]
            ),
            "source_sha256": digest(out / "source.py"),
            "rendered_inputs": len(rows),
            "ordered_evaluations": 2 * len(rows),
            "scope": "No native learnt operator or grammar claim; editors receive semantic analysis labels.",
        },
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("mode", choices=["prepare", "execute", "report"])
    ap.add_argument("--edit-source", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.mode == "prepare":
        prepare(a.edit_source, a.output)
    elif a.mode == "execute":
        execute(a.output, a.device)
    else:
        report(a.output)


if __name__ == "__main__":
    main()
