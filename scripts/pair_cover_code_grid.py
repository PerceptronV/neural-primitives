"""Local, self-contained class/code grids from audited pair-cover validation records."""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.object_selection.data import digest
from language_regularisation.common.provenance import write_json

COLOURS = ("Red", "Blue", "Yellow", "Green")
SHAPES = ("Sphere", "Tetrahedron", "Cube", "Octahedron")
SIZES = (35, 45, 55, 65)
PALETTE = ("#7c3aed", "#0891b2", "#d97706", "#475569")
OBJECT_COLOURS = ("#c43a35", "#2377b8", "#b08900", "#278344")


class GridParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells = self.images = self.held = 0
        self.codes = Counter()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "article" and "data-class" in a:
            self.cells += 1
            self.held += "held" in a.get("class", "").split()
        if tag == "img":
            self.images += 1
            assert a["src"].startswith("data:image/jpeg;base64,")
        if tag == "button" and "data-code" in a:
            self.codes[(a["data-seed"], a["data-class"], a["data-code"])] += 1


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    terminal = json.loads((args.run / "terminal-verification.json").read_text())
    request = json.loads((args.run / "request.json").read_text())
    complete = json.loads((args.dataset / "complete.json").read_text())
    assert digest(args.dataset / "complete.json") == request["dataset_complete_sha256"]
    assert digest(args.dataset / "manifest.json") == complete["manifest_sha256"]
    assert digest(args.dataset / "images.npy") == complete["images_sha256"]
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    bank = np.load(args.dataset / "images.npy", mmap_mode="r")
    image_ids = {r["id"]: i for i, r in enumerate(manifest["images"])}
    expected_rows = manifest["splits"]["val_id"]
    parts, expected_codes, bindings = [], Counter(), []
    for result in sorted(terminal["runs"], key=lambda r: r["seed"]):
        seed = result["seed"]
        directory = args.run / f"pair_cover_resident-seed{seed}"
        assert digest(directory / "checkpoint.pt") == result["checkpoint_sha256"]
        audit_file = directory / "validation-code-audit.json"
        assert digest(audit_file) == result["code_audit_sha256"]
        audit = json.loads(audit_file.read_text())
        assert [r["record_id"] for r in audit["records"]] == [r["id"] for r in expected_rows]
        categories, record_counts = defaultdict(dict), defaultdict(Counter)
        for row, expected in zip(audit["records"], expected_rows):
            assert row["category"] == expected["task"]
            assert row["goal_image_id"] == manifest["images"][expected["goal"]]["id"]
            code = "".join(map(str, row["code"]))
            assert len(code) == 3 and set(code) <= set("0123")
            previous = categories[row["category"]].setdefault(row["goal_image_id"], code)
            assert previous == code, "A goal image changes code across contexts"
            record_counts[row["category"]][code] += 1
        assert len(categories) == 56 and all(len(v) == 8 for v in categories.values())
        assert (
            len({code for v in categories.values() for code in v.values()})
            == result["unique_codes"]
        )
        parts.append(
            f'<div class="seed-view" id="seed-{seed}" data-seed="{seed}" {"hidden" if seed != 1 else ""}>'
        )
        parts.append(
            f'<div class="stats"><strong>{100 * result["accuracy"]:.2f}%</strong> ID accuracy <span>·</span> <strong>{result["unique_codes"]}/64</strong> codes used <span>·</span> <strong>{result["class_pairs_sharing_any_observed_code"]}</strong> class pairs share a code</div><main class="panels">'
        )
        for colour in range(4):
            parts.append(
                f'<section class="panel"><h2><i style="background:{OBJECT_COLOURS[colour]}"></i>{COLOURS[colour]}</h2><div class="matrix"><div></div>'
            )
            parts.extend(f'<div class="column">{size} mm</div>' for size in SIZES)
            for shape in range(4):
                parts.append(f'<div class="rowhead">{SHAPES[shape]}</div>')
                for size in range(4):
                    task = f"c{colour}s{size}h{shape}"
                    label = f"{COLOURS[colour]} {SIZES[size]} mm {SHAPES[shape].lower()}"
                    if task not in categories:
                        assert colour >= 2 and size >= 2 and shape >= 2
                        parts.append(
                            f'<article class="cell held" data-class="{task}" aria-label="{label}"><strong>Held out</strong><small>Not evaluated</small></article>'
                        )
                        continue
                    counts = Counter(categories[task].values())
                    modal = min(counts, key=lambda code: (-counts[code], code))
                    image_id = min(i for i, code in categories[task].items() if code == modal)
                    assert image_id.startswith("val_id/goal/")
                    pixels = Image.fromarray(bank[image_ids[image_id]]).resize((80, 80))
                    buffer = io.BytesIO()
                    pixels.save(buffer, format="JPEG", quality=75)
                    url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
                    parts.append(
                        f'<article class="cell" data-class="{task}" data-codes="{" ".join(sorted(counts))}" aria-label="{label}"><img src="{url}" width="64" height="64" alt="{label}"><div class="label">{html.escape(label)}</div><div class="chips">'
                    )
                    for code, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])):
                        expected_codes[(str(seed), task, code)] += 1
                        digits = "".join(
                            f'<b style="background:{PALETTE[int(d)]}">{d}</b>' for d in code
                        )
                        total_records = sum(record_counts[task].values())
                        title = f"Code {code}: {count}/8 goal views; {record_counts[task][code]}/{total_records} validation records. Click to highlight matching classes."
                        parts.append(
                            f'<button class="code" data-seed="{seed}" data-class="{task}" data-code="{code}" title="{title}" aria-label="{title}">{digits}<small>{count}/8</small></button>'
                        )
                    parts.append("</div></article>")
            parts.append("</div></section>")
        parts.append("</main></div>")
        bindings.append(
            {
                "seed": seed,
                "checkpoint_sha256": result["checkpoint_sha256"],
                "code_audit_sha256": result["code_audit_sha256"],
                "classes": 56,
                "goal_views": 448,
                "codes": result["unique_codes"],
            }
        )
    page = (
        """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Full-coverage experiment — classes and learned codes</title><style>
*{box-sizing:border-box}body{margin:0;padding:20px;background:#f6f7fb;color:#172033;font:14px system-ui,-apple-system,sans-serif}h1{font-size:27px;line-height:1.2;margin:0 0 7px}p{color:#536174;margin:7px 0}header{max-width:1480px;margin:auto}.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:15px 0}.seed-button,#clear{cursor:pointer;border:1px solid #cbd3e2;border-radius:8px;padding:9px 14px;background:white;color:#172033;font:inherit}.seed-button[aria-pressed=true]{background:#172033;color:white;border-color:#172033}.legend{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:12px;margin:10px 0}.legend b{display:inline-grid;place-items:center;width:23px;height:23px;color:white;border-radius:4px}.stats{margin:16px auto;max-width:1480px;color:#536174}.stats strong{color:#172033}.stats span{padding:0 10px}.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;max-width:1480px;margin:auto}.panel{border:1px solid #dde3ee;background:white;border-radius:12px;padding:14px;min-width:0}h2{font-size:18px;margin:0 0 12px;display:flex;gap:9px;align-items:center}h2 i{height:15px;width:15px;border-radius:50%}.matrix{display:grid;grid-template-columns:76px repeat(4,minmax(0,1fr));gap:7px}.column{text-align:center;font-weight:700;padding:5px}.rowhead{display:flex;align-items:center;font-size:11px;font-weight:650;overflow-wrap:anywhere}.cell{min-height:147px;border:1px solid #e1e6f0;border-radius:8px;padding:8px 3px;display:flex;flex-direction:column;align-items:center;gap:5px;transition:opacity .15s}.cell img{border-radius:6px}.label{text-align:center;font-size:10px;color:#5b6578;line-height:1.2}.chips{display:flex;flex-direction:column;gap:4px}.code{display:flex;align-items:center;gap:2px;cursor:pointer;border:0;background:transparent;padding:0}.code b{display:inline-grid;place-items:center;width:22px;height:25px;border-radius:3px;color:white;font:700 16px ui-monospace,monospace}.code small{margin-left:5px;color:#596579;font-size:10px}.held{justify-content:center;text-align:center;color:#7c8492;background:repeating-linear-gradient(135deg,#fafbfc,#fafbfc 7px,#f1f3f7 7px,#f1f3f7 14px)}.held small{font-size:11px}.dim{opacity:.16}.match{outline:2px solid #4058b9;outline-offset:-1px}#selection{color:#3449aa;font-weight:650}footer{max-width:1480px;margin:16px auto;font-size:12px;color:#657087}[hidden]{display:none!important}@media(max-width:900px){.panels{grid-template-columns:1fr}}@media(max-width:520px){body{padding:8px}.panel{padding:8px}.matrix{grid-template-columns:58px repeat(4,minmax(0,1fr));gap:3px}.code b{width:17px;height:22px;font-size:13px}.code small{font-size:9px;margin-left:2px}.cell img{width:52px;height:52px}.rowhead{font-size:10px}}
</style></head><body><header><h1>Every class and its learned code</h1><p>New full-pair-coverage dataset · 1 correct object + 6 distractors · 12,000 training updates · ID validation</p><div class="controls"><span>Model:</span><button class="seed-button" data-seed="0" aria-pressed="false">Seed 0</button><button class="seed-button" data-seed="1" aria-pressed="true">Seed 1 · best ID</button><button class="seed-button" data-seed="2" aria-pressed="false">Seed 2</button><button id="clear">Clear highlight</button><span id="selection" aria-live="polite"></span></div><div class="legend"><span>Code symbols:</span><b style="background:#7c3aed">0</b><b style="background:#0891b2">1</b><b style="background:#d97706">2</b><b style="background:#475569">3</b><span>Click any code to highlight every class sharing it.</span></div><p>Each cell lists <strong>all observed codes</strong>. Fractions count the eight distinct goal views; the image represents the most frequent code.</p></header>"""
        + "".join(parts)
        + """<footer>Eight held-out combinations are marked unevaluated. Code-symbol colours are arbitrary labels, not object attributes. Each view appears in multiple validation examples; hover over a code for record counts. All images and code data stay in this local HTML file.</footer><script>
let activeSeed='1';function selectCode(code){const view=document.getElementById('seed-'+activeSeed);let matches=0;view.querySelectorAll('.cell').forEach(cell=>{const yes=(cell.dataset.codes||'').split(' ').includes(code);cell.classList.toggle('dim',!!code&&!yes);cell.classList.toggle('match',!!code&&yes);if(yes)matches++});document.getElementById('selection').textContent=code?'Code '+code+' · '+matches+' classes':''}
document.querySelectorAll('.seed-button').forEach(button=>button.addEventListener('click',()=>{selectCode(null);activeSeed=button.dataset.seed;document.querySelectorAll('.seed-view').forEach(v=>v.hidden=v.dataset.seed!==activeSeed);document.querySelectorAll('.seed-button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.seed===activeSeed)));selectCode(null)}));document.querySelectorAll('.code').forEach(button=>button.addEventListener('click',()=>selectCode(button.dataset.code)));document.getElementById('clear').addEventListener('click',()=>selectCode(null));document.body.dataset.ready='true';
</script></body></html>"""
    )
    parsed = GridParser()
    parsed.feed(page)
    assert (parsed.cells, parsed.images, parsed.held) == (192, 168, 24)
    assert parsed.codes == expected_codes
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "grid.html").write_text(page)
    write_json(
        args.output / "verification.json",
        {
            "run": str(args.run),
            "dataset": str(args.dataset),
            "seeds": bindings,
            "cells_per_seed": 64,
            "images_per_seed": 56,
            "held_out_per_seed": 8,
            "all_observed_codes_included": True,
            "fractions": "distinct goal views out of 8",
            "new_model_inference": False,
            "final_images_used": False,
            "uploaded": False,
            "html_sha256": digest(args.output / "grid.html"),
            "script_sha256": digest(__file__),
            "html_bytes": len(page.encode()),
        },
    )
    print(
        json.dumps(
            {"html": str(args.output / "grid.html"), "bytes": len(page.encode()), "seeds": bindings}
        )
    )


if __name__ == "__main__":
    main()
