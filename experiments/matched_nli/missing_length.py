"""Generate neural list instructions for a length absent from the support.

A masked-length Transformer learns to recover a complete neural layout from
other observed lengths. The decoder can copy latent byte values from observed
fields or generate them directly. Training uses only pooled training layouts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .layout_search import LayoutGenerator
from .rotation import Transducer


class Generator(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.byte = nn.Embedding(257, width)
        self.word = nn.Embedding(48, width)
        self.addr = nn.Embedding(17, width)
        self.reg = nn.Embedding(2, width)
        self.length = nn.Embedding(34, width)
        self.n = nn.Embedding(17, width)
        self.field = nn.Embedding(32, width)
        self.compress = nn.Linear(32 * width, width)
        self.rows = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, 3 * width, 0.0, batch_first=True, norm_first=True),
            2,
            enable_nested_tensor=False,
        )
        self.key = nn.Linear(width, width)
        self.query = nn.Linear(width, width)
        self.context = nn.Linear(width, width)
        self.read = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)
        )
        self.len_out = nn.Linear(width, 33)
        self.reg_out = nn.Linear(width, 2)
        self.byte_out = nn.Linear(width, 256)
        self.word_out = nn.Linear(width, 48)
        self.addr_out = nn.Linear(width, 17)
        self.copy = nn.Linear(width, 1)

    def forward(self, lens, modes, commands, q):
        batch = torch.arange(len(q), device=q.device)
        observed = (lens >= 0) & (torch.arange(17, device=q.device)[None] != q[:, None])
        length = torch.where(observed, lens, torch.full_like(lens, -1))
        pos = torch.arange(32, device=q.device)
        active = pos[None, None] < length[:, :, None]
        addr, word, byte = commands.unbind(-1)
        obs = self.addr(addr) + self.word(word) + self.byte(byte) + self.reg(modes)[:, :, None]
        obs = obs * active[:, :, :, None]
        row = self.n.weight[None] + self.length(length + 1) + self.compress(obs.flatten(2))
        row = self.rows(row)
        target = row[batch, q]
        queries = self.query(target[:, None] + self.field.weight)
        memory = self.key((obs + self.field.weight + row[:, :, None]).flatten(1, 2))
        alignment = queries @ memory.transpose(1, 2) / queries.shape[-1] ** 0.5
        # With no visible fields, the unconditional branch owns all mass.
        score = alignment.masked_fill(~active.flatten(1)[:, None, :], -1e4)
        weight = score.softmax(-1)
        decoder = queries + self.context(weight @ memory)
        decoder = decoder + self.read(decoder)
        copy_gate = self.copy(decoder).sigmoid() * active.flatten(1).any(1)[:, None, None]
        distribution = (1 - copy_gate) * self.byte_out(decoder).softmax(-1)
        distribution = distribution.scatter_add(
            -1, byte.flatten(1)[:, None].expand(-1, 32, -1), weight * copy_gate
        )
        return (
            self.len_out(target),
            self.reg_out(target),
            self.addr_out(decoder),
            self.word_out(decoder),
            distribution,
        )


def load_data(path, g, device):
    f = np.load(path / "layouts.npz")
    lens = f["length"].astype(np.int64)
    mode = f["mode"].astype(np.int64)
    cmd = f["commands"].astype(np.int64)
    cmd[:, :, :, 2] = g.raw_starts[mode[:, :, None], cmd[:, :, :, 2]]
    return [torch.as_tensor(a, device=device) for a in (lens, mode, cmd)]


def models(root, device):
    ck = torch.load(root / "expanded-rotation/model.pt", map_location=device, weights_only=True)
    net = Transducer(ck["vocab"]).to(device).eval()
    net.load_state_dict(ck["weights"])
    return LayoutGenerator(net, ck["zeros"], root / "expanded-layouts/layouts.npz")


def objective(out, lens, mode, cmd, q):
    batch = torch.arange(len(q), device=q.device)
    length = lens[batch, q]
    m = mode[batch, q]
    target = cmd[batch, q]
    valid = torch.arange(32, device=q.device)[None] < length[:, None]
    ll, mm, aa, ww, byte = out
    loss = F.cross_entropy(ll, length) + 0.15 * F.cross_entropy(mm, m)
    if valid.any():
        loss += F.nll_loss(byte[valid].clamp_min(1e-9).log(), target[:, :, 2][valid])
        use = valid & (q[:, None] > 0)
        if use.any():
            loss += 0.5 * F.cross_entropy(aa[use], target[:, :, 0][use]) + 0.5 * F.cross_entropy(
                ww[use], target[:, :, 1][use]
            )
    return loss


def train(root, out, device, steps):
    torch.manual_seed(901093)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    g = models(root, device)
    data = load_data(root / "expanded-layouts", g, device)
    names = json.loads((root / "expanded-layouts/membership.json").read_text())
    groups = [
        torch.tensor([j for j, (dom, _) in enumerate(names) if dom == d], device=device)
        for d in ("brainfuck", "mlmp")
    ]
    out.mkdir(exist_ok=False)
    model = Generator().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    with (out / "training.jsonl").open("x", buffering=1) as f:
        for it in range(1, steps + 1):
            ids = torch.cat(
                [group[torch.randint(len(group), (32,), device=device)] for group in groups]
            )
            lens, mode, cmd = [a[ids] for a in data]
            q = torch.multinomial((lens >= 0).float(), 1).squeeze(1)
            loss = objective(model(lens, mode, cmd, q), lens, mode, cmd, q)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            if it % 250 == 0 or it == steps:
                f.write(json.dumps({"step": it, "loss": float(loss.detach())}) + "\n")
    torch.save(model.state_dict(), out / "generator.pt")


@torch.inference_mode()
def evaluate(root, model_path, profile, base, out, device):
    torch.set_num_threads(2)
    g = models(root, device)
    net = Generator().to(device).eval()
    net.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    profile = profile / "profiles"
    data = load_data(profile, g, device)
    names = json.loads((profile / "membership.json").read_text())
    pairs = {(d, int(i)): j for j, (d, i) in enumerate(names)}
    out.mkdir(exist_ok=False)
    for d in ("brainfuck", "mlmp"):
        ids = np.load(root / "data" / f"{d}-dev-ids.npy")
        arr = np.load(root / "data" / f"{d}-dev.npy", mmap_mode="r")
        r = [json.loads(line) for line in (base / (d + ".jsonl")).read_text().splitlines()]
        correct = found = won = lost = 0
        with (out / (d + ".jsonl")).open("x", buffering=1) as f:
            for row in r:
                i = row["task"]
                q = row["fold"]
                j = pairs[d, 4 * i + q]
                item = arr[np.flatnonzero(ids == i)[0], q]
                x = item[0][item[0] < 256].astype(int)
                n = len(x)
                pred = row["predicted"]
                original = pred
                code = None
                if data[0][j, n] < 0:
                    found += 1
                    res = net(*[a[j : j + 1] for a in data], torch.tensor([n], device=device))
                    length, m = [int(z.argmax(-1)) for z in res[:2]]
                    addr, word, raw = [z[0, :length].argmax(-1).cpu().numpy() for z in res[2:]]
                    arguments = np.full(length, 256, int)
                    valid = addr < n
                    arguments[valid] = x[addr[valid]]
                    # The generator emits a code using only supports and the
                    # addressable length. Query values enter at execution.
                    starts = g.id_for_raw[m, raw]
                    to = lambda v: torch.as_tensor(v, device=device, dtype=torch.long)
                    pred = (
                        g.net.execute(
                            to([m] * length), to(starts), to(word)[:, None], to(arguments)[:, None]
                        ).tolist()
                        if length
                        else []
                    )
                    code = {
                        "register": m,
                        "address": addr.tolist(),
                        "word": word.tolist(),
                        "initial": starts.tolist(),
                    }
                truth = item[1][item[1] < 256].tolist()
                assert truth == row["expected"]
                correct += pred == truth
                won += pred == truth and original != truth
                lost += pred != truth and original == truth
                f.write(json.dumps(row | {"predicted": pred, "masked_code": code}) + "\n")
        print(d, len(r), correct, found, won, lost, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("train")
    for k in ("root", "output"):
        t.add_argument(k, type=Path)
    t.add_argument("--steps", type=int, default=3000)
    e = sub.add_parser("evaluate")
    for k in ("root", "model", "profile", "baseline", "output"):
        e.add_argument(k, type=Path)
    for z in (t, e):
        z.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if a.action == "train":
        train(a.root, a.output, a.device, a.steps)
    else:
        evaluate(a.root, a.model, a.profile, a.baseline, a.output, a.device)
