"""Ordered, cumulative architecture changes on the matched Comp-I learning curve."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nli_matched_hour import BATCH, LR, UPSTREAM_COMMIT, write
from nli_pilot_models import PilotModel
from language_regularisation.models.symbolic.shared.attention import Positions

PILOT = Path("runs/nli-matched-hour-20261205-v1")
UPSTREAM = Path("runs/nli-author-source-20261205")
HORIZON = 32_000
ENDPOINT = 6_000
STAGES = ["add instruction before attention", "pre-head generator normalisation",
          "shared value embedding", "lab pair encoder", "lab interpreter initialisation"]


class CumulativeModel(PilotModel):
    def __init__(self, stage, *, changes=None):
        super().__init__("local", UPSTREAM)
        if changes is None:
            changes = tuple(stage >= index for index in range(5))
        elif stage is not None or len(changes) != 5 or any(type(value) is not bool for value in changes):
            raise ValueError("Select a cumulative stage or five independent boolean changes")
        self.inject_instruction, self.pre_head_norm, shared_values, self.lab_encoder, lab_d_init = changes
        self.stage = stage
        if self.inject_instruction:
            for layer in self.consumer.transition:
                layer.cross = layer.cross_norm = None
        if self.pre_head_norm:
            self.producer.score_norm = nn.LayerNorm(64)
        if shared_values:
            self.consumer.embedding = self.producer.embedding.weight
        if self.lab_encoder:
            self.producer.pair_encoder.types = None
            self.producer.pair_encoder.positions = Positions(64, 24)
            self.producer.pair_encoder.encoder = nn.TransformerEncoderLayer(
                64, 4, 128, dropout=0, norm_first=True, batch_first=True)
        if lab_d_init:
            with torch.no_grad():
                self.consumer.control.embedding.mul_(50)
                # PyTorch MHA uses one Xavier-uniform [3d,d] projection
                # and zero biases. The local block stores three [d,d] linears
                # initialised uniformly in ±1/sqrt(d); rescale the same draws.
                for layer in self.consumer.transition:
                    attention = layer.attention
                    for projection in (attention.query, attention.key, attention.value):
                        projection.weight.mul_(1.5 ** 0.5)
                        projection.bias.zero_()
                    attention.output.bias.zero_()

    def logits(self, e):
        if self.pre_head_norm:
            return self.producer.head(self.producer.score_norm(e))
        return super().logits(e)

    def encode(self, x, y):
        if not self.lab_encoder:
            return super().encode(x, y)
        batch, pairs, length = x.shape
        enc = self.producer.pair_encoder
        embed = self.producer.embedding
        slots = enc.slots.expand(batch * pairs, -1, -1)
        seq = torch.cat([slots, embed(x.flatten(0, 1) + 1), embed(y.flatten(0, 1) + 1)], dim=1)
        hidden = enc.encoder(enc.positions(seq))[:, :slots.shape[1]]
        return hidden.reshape(batch, pairs, slots.shape[1], -1).mean(1)

    def interpret(self, x, program, tau):
        if not self.inject_instruction:
            return super().interpret(x, program, tau)
        d = self.consumer
        state = F.one_hot(x + 1, d.config.observation_vocab).to(d.embedding)
        controls = d.control(program)
        for i in range(program.shape[1]):
            h = d.positions(state @ d.embedding) + controls[:, i, None]
            for layer in d.transition:
                h = layer(h)
            scores = d.readout(h)
            candidate = scores.softmax(-1) if tau is None else F.gumbel_softmax(scores, tau=tau)
            skip = program[:, i, 0, None, None]
            state = skip * state + (1 - skip) * candidate
        return state.clamp_min(1e-9).log()[..., 1:]


def load():
    with np.load(PILOT / "data.npz") as data:
        return [torch.tensor(data[k], dtype=torch.long, device="cuda")
                for k in ("train_x", "train_y", "d1_x", "d1_y")]


def train(stage, seed, out, model_factory=CumulativeModel):
    tx, ty, vx, vy = load()
    torch.manual_seed(47200 + seed)
    model = model_factory(stage).cuda()
    sampler = torch.Generator(device="cuda").manual_seed(32910 + seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history = []
    start = time.monotonic()
    for step in range(1, ENDPOINT + 1):
        frac = (step - 1) / (HORIZON - 1)
        opt.param_groups[0]["lr"] = LR * 0.5 * (1 + np.cos(np.pi * frac))
        ids = torch.randint(len(tx), (BATCH,), generator=sampler, device="cuda")
        x, y = tx[ids], ty[ids]
        logits = model.logits(model.encode(x[:, :-1], y[:, :-1]))
        z = F.gumbel_softmax(logits, tau=8.0 + (0.1-8.0)*frac, hard=False)
        logp = model.interpret(x[:, -1], z, 2.0 + (0.1-2.0)*frac)
        nll = -logp.gather(-1, y[:, -1, :, None]).squeeze(-1).sum(-1).mean()
        prob = logits.softmax(-1).clamp(1e-7, 1-1e-7)
        reuse = (1 - torch.log1p(-prob).sum(dim=(0, 1)).exp()).sum()
        loss = nll + 1e-5 * reuse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 2000 == 0:
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            model.eval()
            with torch.no_grad():
                p = model.logits(model.encode(vx[:, :-1], vy[:, :-1])).softmax(-1)
                pred = model.interpret(vx[:, -1], p, None).argmax(-1)
                ok = (pred == vy[:, -1]).all(-1)
                history.append(dict(update=step, exact=int(ok.sum()), loss=float(loss.detach()),
                                    skips=int((p.argmax(-1)==0).all(-1).sum())))
            model.train()
            write(out/f"progress-{seed}.json", history[-1])
    torch.save(model.state_dict(), out / f"seed-{seed}.pt")
    write(out / f"seed-{seed}.json", dict(stage=stage, seed=seed, history=history, n=len(vx),
          elapsed_seconds=time.monotonic()-start, predictions=pred.tolist()))
    print(stage, seed, history, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.mha.set_fastpath_enabled(False)
    if args.stage is not None:
        for seed in args.seeds:
            train(args.stage, seed, args.out)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    scores = []
    settings = json.loads((PILOT/"training/lab/settings.json").read_text())
    assert settings["upstream"] == UPSTREAM_COMMIT
    assert hashlib.sha256((PILOT/"data.npz").read_bytes()).hexdigest() == settings["data_sha256"]
    for seed in range(3):
        j = json.loads((PILOT/f"training/lab/seed-{seed}.json").read_text())
        scores.append(next(h["id"] for h in j["history"] if h["update"] == ENDPOINT))
    write(args.out/"settings.json", dict(lab_counts=scores, data_sha256=settings["data_sha256"],
          stages=STAGES, endpoint=ENDPOINT, full_clock=HORIZON, seeds=[0,1,2],
          stopping_rule="First stage whose three-seed total reaches lab total on same 192 familiar queries",
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    results = []
    with np.load(PILOT/"data.npz") as data:
        targets = data["d1_y"][:, -1]
    for stage, name in enumerate(STAGES):
        sub = args.out/f"stage-{stage}"
        sub.mkdir()
        jobs = []
        for gpu, seeds in [(0, [0, 2]), (1, [1])]:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            log = (sub/f"gpu-{gpu}.log").open("w")
            try:
                jobs.append(subprocess.Popen([sys.executable, "-u", __file__, str(sub), "--stage",
                           str(stage), "--seeds", *map(str,seeds)], env=env, stdout=log, stderr=log))
            finally:
                log.close()
        if any(code != 0 for code in [job.wait() for job in jobs]):
            raise RuntimeError(f"Worker failure in {sub}")
        counts = []
        for seed in range(3):
            j = json.loads((sub/f"seed-{seed}.json").read_text())
            pred = np.array(j["predictions"])
            assert pred.shape == targets.shape and j["n"] == len(targets)
            exact = int((pred == targets).all(axis=1).sum())
            assert exact == j["history"][-1]["exact"]
            counts.append(exact)
        results.append(dict(stage=stage, name=name, counts=counts, passed=sum(counts)>=sum(scores)))
        write(args.out/"results.json", results)
        print(results[-1], flush=True)
        if results[-1]["passed"]:
            break

if __name__ == "__main__":
    main()
