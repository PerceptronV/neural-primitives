"""Make a self-contained HTML class grid from the verified frozen code atlas."""

import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--atlas", type=Path, required=True)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
a = json.loads((args.atlas / "atlas.json").read_text())
rows = json.loads((args.atlas / "record-codes.json").read_text())
lookup = {tuple(r["factors"]): r for r in a["categories"]}
bank = np.load(args.dataset / "images.npy", mmap_mode="r")
manifest = json.loads((args.dataset / "manifest.json").read_text())
colours = ["Red", "Blue", "Yellow", "Green"]
shapes = ["Sphere", "Tetrahedron", "Cube", "Octahedron"]
colour_hex = ["#c43a35", "#2377b8", "#b08900", "#278344"]
palette = ["#7c3aed", "#0891b2", "#d97706", "#475569"]
parts = []
used_images = []
for colour in range(4):
    parts.append(
        f'<section class="panel"><h2 style="--object:{colour_hex[colour]}"><i></i>{colours[colour]}</h2><div class="matrix"><div></div>'
    )
    for size in [35, 45, 55, 65]:
        parts.append(f'<div class="column">{size} mm</div>')
    for shape in range(4):
        parts.append(f'<div class="rowhead">{shapes[shape]}</div>')
        for size in range(4):
            factors = (colour, size, shape)
            label = f"{colours[colour]} {[35, 45, 55, 65][size]} mm {shapes[shape].lower()}"
            cat = lookup.get(factors)
            if cat is None:
                parts.append(
                    f'<article class="cell held" aria-label="{label}" data-class="{colour}{size}{shape}"><span>Held out</span><small>No evaluated code</small></article>'
                )
                continue
            image_id = min(
                r["goal_image"]
                for r in rows
                if tuple(r["factors"]) == factors and r["code"] == cat["modal_code"]
            )
            assert manifest["images"][image_id]["id"].startswith("val_id/goal/")
            used_images.append(image_id)
            image = Image.fromarray(bank[image_id]).resize((80, 80))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=65)
            url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
            parts.append(
                f'<article class="cell" aria-label="{label}" data-class="{colour}{size}{shape}" data-codes="{" ".join(cat["counts"])}"><img src="{url}" alt="{label}" width="64" height="64"><div class="label">{html.escape(label)}</div>'
            )
            for code, count in sorted(cat["counts"].items(), key=lambda item: (-item[1], item[0])):
                digits = "".join(
                    f'<span style="background:{palette[int(d)]}">{d}</span>' for d in code
                )
                parts.append(
                    f'<button class="code" data-code="{code}" title="Highlight all classes producing {code}" aria-label="Code {code}, {count} of 20 records">{digits}<small>{count}/20</small></button>'
                )
            parts.append("</article>")
    parts.append("</div></section>")
content = (
    """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Stage 1 class and code grid</title><style>
*{box-sizing:border-box}body{margin:0;padding:18px;background:#f7f8fc;color:#172033;font:14px system-ui,-apple-system,sans-serif}header{margin-bottom:18px}h1{font-size:24px;line-height:1.2;margin:0 0 8px}p{margin:6px 0;color:#526078}.legend{display:flex;gap:12px;align-items:center;flex-wrap:wrap;font-size:12px}.legend b{display:inline-grid;place-items:center;width:23px;height:23px;color:white;border-radius:4px;margin-right:4px}#clear{border:1px solid #d3d9e4;border-radius:6px;padding:6px 12px;background:white;color:#172033;cursor:pointer}.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.panel{background:white;border:1px solid #dfe3ed;border-radius:12px;padding:14px;min-width:0}h2{font-size:18px;margin:0 0 12px;display:flex;align-items:center;gap:8px}h2 i{width:15px;height:15px;border-radius:50%;background:var(--object)}.matrix{display:grid;grid-template-columns:78px repeat(4,minmax(0,1fr));gap:7px}.column{font-weight:700;text-align:center;padding:5px}.rowhead{display:flex;align-items:center;font-size:11px;font-weight:650;overflow-wrap:anywhere}.cell{border:1px solid #e4e8f0;border-radius:8px;padding:8px 4px;min-height:133px;display:flex;align-items:center;flex-direction:column;gap:5px;transition:opacity .15s,box-shadow .15s}.cell img{border-radius:6px;width:64px;height:64px;object-fit:contain}.label{font-size:10px;text-align:center;color:#5b6578;line-height:1.2}.code{display:flex;align-items:center;gap:2px;border:0;background:transparent;padding:0;cursor:pointer;color:inherit}.code span{display:inline-grid;place-items:center;min-width:23px;height:26px;border-radius:3px;color:white;font:700 16px ui-monospace,monospace}.code small{font-size:9px;color:#606b7c;margin-left:3px}.held{justify-content:center;background:repeating-linear-gradient(135deg,#fafbfc,#fafbfc 7px,#f2f4f8 7px,#f2f4f8 14px);color:#7c8492;text-align:center}.held small{font-size:10px}.dim{opacity:.18}.match{box-shadow:0 0 0 2px #3449aa;border-color:#3449aa}#selected{font-weight:650;color:#3449aa}footer{font-size:11px;color:#657087;margin-top:14px}@media(max-width:1000px){.panels{grid-template-columns:1fr}}@media(max-width:520px){body{padding:8px}.panel{padding:8px}.matrix{grid-template-columns:60px repeat(4,minmax(0,1fr));gap:3px}.code span{min-width:17px;height:23px;font-size:14px}.code small{font-size:8px}.cell img{width:52px;height:52px}.cell{padding:6px 2px}.label{font-size:9px}.rowhead{font-size:10px}}
</style><header><h1>Every class and its learned code</h1><p>Scheduled model · seed 1 · 56 evaluated classes · 17 codes · 100% ID validation</p><div class="legend">SYMBOLS: <span><b style="background:#7c3aed">0</b></span><span><b style="background:#0891b2">1</b></span><span><b style="background:#d97706">2</b></span><span><b style="background:#475569">3</b></span><span>Click a code to highlight its classes.</span><button id="clear">Show all</button><span id="selected"></span></div></header><main class="panels">"""
    + "".join(parts)
    + """</main><footer>Each cell shows every observed code for that class. Fractions are counts out of 20 validation records. Eight held-out combinations have no evaluated code. Symbol colours are labels, not object meanings.</footer><script>
const cells=[...document.querySelectorAll('.cell')];function select(code){cells.forEach(c=>{const yes=(c.dataset.codes||'').split(' ').includes(code);c.classList.toggle('dim',!!code&&!yes);c.classList.toggle('match',!!code&&yes)});document.getElementById('selected').textContent=code?'Code '+code:''}document.querySelectorAll('.code').forEach(b=>b.addEventListener('click',()=>select(b.dataset.code)));document.getElementById('clear').addEventListener('click',()=>select(null));
</script></html>"""
)
assert len(lookup) == 56 and len(used_images) == 56
assert content.count("data-class=") == 64
assert len(content.encode()) < 256 * 1024
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(content)
print(
    json.dumps(
        {
            "html": str(args.output),
            "bytes": len(content.encode()),
            "cells": 64,
            "evaluated": 56,
            "held_out": 8,
            "all_observed_codes_included": True,
        }
    )
)
