"""Display the exact learned messages of an audited OOD-selected checkpoint."""

import argparse
import html
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT, producer
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, write_json
from scripts.analyse_selection_disentanglement import ontology_layout, symbol_palette


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    root, out = args.run, args.output
    out.mkdir(parents=True, exist_ok=False)
    verification = read(root / "verification.json")
    summary = read(root / "tracking/summary.json")
    path = root / "best-ood-accuracy.pt"
    sha = digest(path)
    assert verification["passed"] and sha == verification["best_sha256"]
    assert digest(root / "tracking/summary.json") == verification["summary_sha256"]
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    best = summary["best"]
    age = saved["training"]["selected_update"]
    assert age == best["updates"] and sha == best["best_checkpoint_sha256"]
    assert digest(args.dataset / "complete.json") == saved["binding"]["dataset_complete_sha256"]
    assert all(
        digest(ROOT / n) == digest(root / "sources" / n) == h
        for n, h in saved["binding"]["sources"].items()
    )
    files = [Path(__file__).resolve(), ROOT / "scripts/analyse_selection_disentanglement.py"]
    analysis_sources = {str(f.relative_to(ROOT.resolve())): digest(f) for f in files}
    for f in files:
        dest = out / "sources" / f.relative_to(ROOT.resolve())
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write_json(
        out / "request.json",
        {
            "checkpoint": str(path),
            "checkpoint_sha256": sha,
            "selected_update": age,
            "sources": analysis_sources,
            "dataset_complete_sha256": saved["binding"]["dataset_complete_sha256"],
            "scope": "Read-only message inspection on ID/OOD validation goal views; no final-ID inference or fitting",
        },
    )
    data = load(args.dataset, final=True)
    manifest = read(args.dataset / "manifest.json")
    names, held_out, _ = ontology_layout(manifest)
    p = producer("learned", cfg, cfg["seed"], args.device)
    p.load_state_dict(saved["producer"])
    p.eval()
    assert module_hash(p) == saved["producer_hash"]
    categories = defaultdict(list)
    view_rows = []
    outcomes = {}
    for split in ["val_id", "test_ood"]:
        trial_path = root / "tracking" / f"best-recheck-{split}.npz"
        assert digest(trial_path) == best[split]["trials_sha256"]
        arr = np.load(trial_path)
        assert np.array_equal(arr["target"], [r["target"] for r in data[split].rows])
        assert np.array_equal(arr["identity_correct"], arr["identity_predicted"] == arr["target"])
        assert int(arr["identity_correct"].sum()) == best[split]["identity"]["correct"]
        unique = {}
        counts = defaultdict(list)
        for i, (row, code) in enumerate(zip(data[split].rows, arr["code_ids"])):
            key = row["goal"]
            code = tuple(map(int, code))
            factors = tuple(row["factors"])
            if key in unique:
                assert unique[key][1:] == (code, factors)
            else:
                unique[key] = (i, code, factors)
            counts[factors].append(bool(arr["identity_correct"][i]))
        ordered = sorted(unique)
        encoded = []
        with torch.inference_mode():
            for start in range(0, len(ordered), 128):
                batch = data[split].batch(
                    [unique[k][0] for k in ordered[start : start + 128]], args.device
                )
                encoded.extend(p(batch["goal"]).validate(hard=True).ids.cpu().tolist())
        for key, code in zip(ordered, encoded):
            _, recorded, factors = unique[key]
            assert tuple(code) == recorded
            assert tuple(manifest["images"][key]["category"]) == factors
            label = " ".join(names[j][factors[j]] for j in range(3))
            categories[factors].append(recorded)
            view_rows.append(
                {
                    "category": label,
                    "split": split,
                    "image_id": manifest["images"][key]["id"],
                    "code": " ".join(map(str, code)),
                    **{f"slot_{j + 1}": int(x) for j, x in enumerate(code)},
                }
            )
        for factors, correct in counts.items():
            outcomes[factors] = {"correct": sum(correct), "records": len(correct)}
    entries = []
    for factors in sorted(categories, key=lambda f: (f[0], f[2], f[1])):
        counts = Counter(categories[factors])
        modal = min(counts, key=lambda c: (-counts[c], c))
        entries.append(
            {
                "factors": list(factors),
                "label": " ".join(names[j][factors[j]] for j in range(3)),
                "ood": factors in held_out,
                "modal_code": list(modal),
                "modal_views": counts[modal],
                "views": sum(counts.values()),
                "variants": [
                    {"code": list(k), "views": n}
                    for k, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
                ],
                **outcomes[factors],
            }
        )
    assert len(entries) == 27 and all(e["views"] == 8 for e in entries)
    assert sum(e["ood"] for e in entries) == 4 and len(view_rows) == 216
    report = {
        "checkpoint_sha256": sha,
        "selected_update": age,
        "seed": cfg["seed"],
        "slots": cfg["slots"],
        "alphabet": cfg["alphabet"],
        "categories": entries,
        "unique_codes": len({tuple(v) for codes in categories.values() for v in codes}),
        "view_consistent_categories": sum(len(e["variants"]) == 1 for e in entries),
        "ood_view_consistent_categories": sum(
            e["ood"] and len(e["variants"]) == 1 for e in entries
        ),
        "id_accuracy": best["val_id"]["identity"]["accuracy"],
        "ood_accuracy": best["test_ood"]["identity"]["accuracy"],
        "all_saved_codes_independently_reencoded": True,
        "weights_updated": False,
        "test_id_evaluated": False,
    }
    write_json(out / "summary.json", report)
    write_json(out / "all-view-codes.json", view_rows)
    plt = use_headless()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    palette = symbol_palette(cfg["alphabet"])
    matrix = np.array([e["modal_code"] for e in entries])
    fig, ax = plt.subplots(figsize=(11, 11.5), layout="constrained")
    ax.imshow(
        matrix, cmap=ListedColormap(palette), vmin=-0.5, vmax=cfg["alphabet"] - 0.5, aspect="auto"
    )
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center", color="white", fontsize=9)
    labels = [e["label"] + ("  [OOD]" if e["ood"] else "") for e in entries]
    ax.set_yticks(range(len(entries)), labels, fontsize=10)
    ax.set_xticks(range(cfg["slots"]), range(1, cfg["slots"] + 1))
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(
        f"Message slot (symbols 0–{cfg['alphabet'] - 1} are arbitrary labels)", labelpad=12
    )
    ax.set_xlim(-0.5, cfg["slots"] + 2.3)
    ax.set_ylim(len(entries) - 0.5, -0.5)
    ax.grid(False)
    for i, e in enumerate(entries):
        ax.text(cfg["slots"], i, f"{e['modal_views']}/{e['views']} views", va="center", fontsize=9)
        if e["ood"]:
            ax.add_patch(
                Rectangle(
                    (-0.5, i - 0.49),
                    cfg["slots"],
                    0.98,
                    fill=False,
                    edgecolor="#ea580c",
                    linewidth=2,
                )
            )
            ax.get_yticklabels()[i].set_color("#c2410c")
        if i in [8, 17]:
            ax.axhline(i + 0.5, color="white", linewidth=4)
    title = f"{cfg['slots']}×{cfg['alphabet']} seed {cfg['seed']}, update {age}: modal message for every category (OOD {100 * report['ood_accuracy']:.2f}%)"
    save_figure(fig, out / "code-map.pdf", title=title, data=view_rows)
    fig.savefig(out / "code-map.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    parts = [
        '<!doctype html><meta charset="utf-8"><title>Selected checkpoint codes</title><style>body{font:15px system-ui;margin:24px}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}.ood{background:#fff2dc}code{font-size:15px;white-space:pre}small{color:#555}button{font:inherit;cursor:pointer}.dim{opacity:.2}</style>',
        f'<h1>{html.escape(title)}</h1><p>Every observed code is listed. Counts use eight distinct goal views per category. Orange rows are OOD. Click a code to highlight categories sharing it; <button onclick="highlight(null)">clear</button>.</p><table><tr><th>Category</th><th>Code: slots 1–{cfg["slots"]}</th><th>Views</th><th>Task accuracy</th></tr>',
    ]
    for e in entries:
        variants = [" ".join(map(str, v["code"])) for v in e["variants"]]
        for v, code in zip(e["variants"], variants):
            parts.append(
                f'<tr class="{"ood" if e["ood"] else ""}" data-codes="{"|".join(variants)}"><td>{html.escape(e["label"])}{" [OOD]" if e["ood"] else ""}</td><td><button onclick="highlight(this.textContent)"><code>{code}</code></button></td><td>{v["views"]}/8</td><td>{e["correct"]}/{e["records"]}</td></tr>'
            )
    parts.append(
        '</table><p>These are categorical symbol IDs, not scalar quantities or predefined factor labels. The checkpoint was selected using OOD validation accuracy.</p><script>function highlight(code){document.querySelectorAll("tr[data-codes]").forEach(r=>r.classList.toggle("dim",!!code&&!r.dataset.codes.split("|").includes(code)))}</script>'
    )
    (out / "all-codes.html").write_text("".join(parts))
    assert module_hash(p) == saved["producer_hash"] and all(t.grad is None for t in p.parameters())
    assert digest(path) == sha
    assert all(digest(ROOT / n) == h for n, h in saved["binding"]["sources"].items())
    assert all(digest(ROOT / n) == h for n, h in analysis_sources.items())
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "checkpoint_unchanged": True,
            "all216_views_reencoded": True,
            "all_saved_code_ids_match": True,
            "complete27_categories": True,
            "all_variants_retained": True,
            "summary_sha256": digest(out / "summary.json"),
        },
    )
    print(json.dumps({k: v for k, v in report.items() if k != "categories"}, indent=2))


if __name__ == "__main__":
    main()
