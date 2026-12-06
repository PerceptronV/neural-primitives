"""Adaptive follow-up: exact-forward bijective recoding, Sinkhorn surrogate gradients only."""

import argparse
import copy
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.model import SelectionAdapter, SelectionConsumer
from experiments.object_selection.run import producer
from language_regularisation.common.interfaces import Producer, Program
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import fresh_consumer
from language_regularisation.training.core import BatchSchedule
from language_regularisation.training.functional import clip_gradients, differentiable_adam_step
from language_regularisation.training.meta import _batch_loss
from scripts.meta_structure_train import meta, query, runtime, snapshot, verify

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def log_sinkhorn(logits, iterations=20, temperature=1.0):
    z = logits / temperature
    for _ in range(iterations):
        z = z - z.logsumexp(-1, keepdim=True)
        z = z - z.logsumexp(-2, keepdim=True)
    return z.exp()


class BijectiveProducer(Producer):
    def __init__(self, base, *, diagonal=0.001, temperature=1.0, sinkhorn_steps=20):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.assignment = nn.Parameter(torch.eye(256) * diagonal)
        ids = torch.arange(256)
        words = torch.stack([(ids // 64) % 4, (ids // 16) % 4, (ids // 4) % 4, ids % 4], -1)
        self.register_buffer("word_features", F.one_hot(words, 4).float().flatten(1))
        self.register_buffer("mapping", ids.clone())
        self.temperature, self.sinkhorn_steps = temperature, sinkhorn_steps
        self.forward_calls = 0

    @torch.no_grad()
    def refresh_mapping(self):
        rows, columns = linear_sum_assignment(-self.assignment.detach().double().cpu().numpy())
        if not np.array_equal(rows, np.arange(256)) or len(set(columns.tolist())) != 256:
            raise RuntimeError("Hungarian result is not a total bijection")
        self.mapping.copy_(torch.as_tensor(columns, device=self.mapping.device))
        return columns

    def from_ids(self, ids):
        soft_assignment = log_sinkhorn(self.assignment, self.sinkhorn_steps, self.temperature)
        soft = (soft_assignment[ids] @ self.word_features).reshape(-1, 4, 4)
        hard = self.word_features[self.mapping[ids]].reshape(-1, 4, 4)
        values = hard + (soft - soft.detach())
        if not torch.equal(values.detach(), hard):
            raise RuntimeError("Surrogate changed the exact hard forward")
        self.forward_calls += 1
        return Program(
            values, torch.ones(values.shape[:2], device=values.device, dtype=torch.bool)
        ).validate(hard=True)

    def forward(self, images):
        with torch.no_grad():
            program = self.base(images).validate(hard=True)
            if not program.mask.all():
                raise RuntimeError("This control requires all four original slots active")
            symbols = program.ids
            ids = (symbols * torch.tensor([64, 16, 4, 1], device=symbols.device)).sum(-1)
        return self.from_ids(ids)

    def audit_permutation(self):
        values = self.from_ids(torch.arange(256, device=self.assignment.device)).values.detach()
        symbols = values.argmax(-1)
        recovered = (symbols * torch.tensor([64, 16, 4, 1], device=symbols.device)).sum(-1)
        assert torch.equal(recovered, self.mapping)
        assert torch.equal(
            self.mapping.sort().values, torch.arange(256, device=self.mapping.device)
        )
        assert torch.equal(
            recovered[torch.argsort(self.mapping)], torch.arange(256, device=self.mapping.device)
        )
        assert torch.equal(values, F.one_hot(symbols, 4).float())
        return {
            "all256_forward_messages_exact_one_hot": True,
            "all256_outputs_unique": True,
            "inverse_exact": True,
            "changed_message_ids": int(
                (self.mapping != torch.arange(256, device=self.mapping.device)).sum()
            ),
        }


def prepare(config, out):
    cfg = read(config)
    cfg["scipy_version"] = scipy.__version__
    cfg = snapshot(out, cfg)
    destination = out / "source/scripts/meta_structure_learned_bijection.py"
    shutil.copy2(__file__, destination)
    binding = read(out / "binding.json")
    binding["sources"]["scripts/meta_structure_learned_bijection.py"] = digest(destination)
    for name in ["meta_structure_bijection.py", "meta_structure_entropy_floor.py"]:
        target = out / "source/scripts" / name
        shutil.copy2(ROOT / "scripts" / name, target)
        binding["sources"][f"scripts/{name}"] = digest(target)
    write_json(out / "binding.json", binding)
    write_json(out / "status.json", {"stage": "prepared", "full_training_launched": False})


def get_models(cfg, device):
    saved = torch.load(cfg["parent"], map_location="cpu", weights_only=False)
    base = producer("learned", saved["config"], 0, device).eval()
    base.load_state_dict(saved["producer"])
    assert module_hash(base) == saved["producer_hash"]
    p = BijectiveProducer(
        base,
        diagonal=cfg["assignment_initial_diagonal"],
        temperature=cfg["assignment_temperature"],
        sinkhorn_steps=cfg["sinkhorn_iterations"],
    ).to(device)
    p.refresh_mapping()
    assert torch.equal(p.mapping, torch.arange(256, device=device))
    return p, saved


def two_step_identity(p, data, cfg, device):
    learner_seed = seed_for("outer-learner", 0, 0, 0)
    c = fresh_consumer(lambda: SelectionConsumer("learned", 4, 4), learner_seed, device)
    other = copy.deepcopy(c)
    params = [dict(c.named_parameters()), dict(other.named_parameters())]
    buffers = [dict(c.named_buffers()), dict(other.named_buffers())]
    states = [None, None]
    schedule = BatchSchedule(
        len(data["train_fit"]), cfg["inner_batch"], seed_for("order", learner_seed)
    )
    losses = []
    for _ in range(2):
        batch = data["train_fit"].batch(schedule.next(), device)
        reference = p.base(batch["goal"]).validate(hard=True)
        candidate = p(batch["goal"]).validate(hard=True)
        assert torch.equal(reference.values, candidate.values)
        step_losses = []
        for i, (g, d) in enumerate([(p.base, c), (p, other)]):
            loss = _batch_loss(g, d, params[i], buffers[i], SelectionAdapter(), batch, True)
            raw = torch.autograd.grad(
                loss, tuple(params[i].values()), create_graph=True, allow_unused=True
            )
            grads = {
                k: v if v is not None else torch.zeros_like(params[i][k])
                for k, v in zip(params[i], raw)
            }
            params[i], states[i] = differentiable_adam_step(
                params[i],
                clip_gradients(grads, cfg["gradient_clip"]),
                states[i],
                lr=cfg["inner_lr"],
            )
            step_losses.append(float(loss.detach()))
        assert step_losses[0] == step_losses[1]
        for key in params[0]:
            assert torch.equal(params[0][key].detach(), params[1][key].detach()), key
            for moment in ["m", "v"]:
                assert torch.equal(states[0][moment][key].detach(), states[1][moment][key].detach())
        losses.append(step_losses)
    p.zero_grad(set_to_none=True)
    return {
        "initial_program_forward_bitwise_equal": True,
        "two_actual_functional_Adam_updates_bitwise_equal": True,
        "all_parameters_and_Adam_moments_equal": True,
        "losses": losses,
        "learner_seed": learner_seed,
    }


def preflight(out, device):
    cfg, _binding = verify(out)
    assert scipy.__version__ == cfg["scipy_version"]
    destination = out / "preflight"
    destination.mkdir(exist_ok=False)
    p, saved = get_models(cfg, device)
    data = load(cfg["dataset"], device, final=False)
    original_hash = module_hash(p.base)
    identity = two_step_identity(p, data, cfg, device)
    write_json(destination / "identity-equivalence.json", identity)
    optimiser = torch.optim.Adam([p.assignment], lr=cfg["producer_lr"])
    records = []
    torch.cuda.reset_peak_memory_stats(device)
    for iteration in range(2):
        start = time.perf_counter()
        p.refresh_mapping()
        before = p.audit_permutation()
        q, ids = query(data, cfg, 0, iteration)
        optimiser.zero_grad(set_to_none=True)
        loss, record = meta(p, data, q, cfg, 0, iteration, device)
        grad = p.assignment.grad
        assert grad is not None and torch.isfinite(grad).all() and float(grad.norm()) > 0
        assert all(v.grad is None and not v.requires_grad for v in p.base.parameters())
        assert module_hash(p.base) == original_hash == saved["producer_hash"]
        grad_norm = float(grad.norm())
        torch.nn.utils.clip_grad_norm_(
            [p.assignment], cfg["gradient_clip"], error_if_nonfinite=True
        )
        optimiser.step()
        p.refresh_mapping()
        after = p.audit_permutation()
        records.append(
            {
                "iteration": iteration,
                "query_indices": ids,
                "meta_loss": float(loss),
                "assignment_gradient_norm": grad_norm,
                "before": before,
                "after": after,
                "meta_record": record,
                "elapsed_seconds": time.perf_counter() - start,
            }
        )
        write_json(destination / "progress.json", records)
    # G0 is frozen and the map is a total permutation: exact finite collision identity is checked on every cached evaluation board below.
    from experiments.object_selection.teachability import collision_report
    from scripts.meta_structure_bijection import relabel
    from scripts.meta_structure_entropy_floor import conditional_entropy_floor

    source = Path(cfg["baseline_acquisition"])
    old_codes = np.load(source / "original-codes.npy")
    permutation = p.mapping.detach().cpu().numpy()
    new_codes = relabel(old_codes, permutation)
    assert np.array_equal(relabel(new_codes, np.argsort(permutation)), old_codes)
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    invariance = {}
    for name, rows in [
        ("old_id", manifest["splits"]["val_id"]),
        ("old_ood", manifest["splits"]["test_ood"]),
        ("bidirectional", read(source / "bidirectional.json")),
    ]:
        old = collision_report(rows, old_codes)
        new = collision_report(rows, new_codes)
        for key in ["records", "unique_codes", "conflict_groups", "unavoidable_errors", "ceiling"]:
            assert old[key] == new[key]
        a = conditional_entropy_floor(rows, old_codes)
        b = conditional_entropy_floor(rows, new_codes)
        assert a == b
        invariance[name] = a
    report = {
        "passed": True,
        "identity": identity,
        "two_real_outer_updates": records,
        "frozen_G_hash": original_hash,
        "frozen_G_unchanged": True,
        "finite_nonzero_assignment_gradients": True,
        "all_inner_and_query_forwards_exact_hard": True,
        "exact_permutation_checks": p.audit_permutation(),
        "all_finite_collision_and_entropy_floors_unchanged": invariance,
        "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "forward_calls": p.forward_calls,
        "binding_sha256": digest(out / "binding.json"),
        "full_training_launched": False,
        "scope": "Disposable two-update preflight, not a selected model or scientific outcome. Full training must restart from identity with the fixed protocol, not inherit these updates.",
    }
    write_json(destination / "verification.json", report)
    write_json(
        out / "status.json",
        {"stage": "preflight_complete", "pid": os.getpid(), "full_training_launched": False},
    )
    print(
        json.dumps(
            {
                "passed": True,
                "seconds_per_outer": [r["elapsed_seconds"] for r in records],
                "peak_cuda_mib": report["peak_cuda_mib"],
                "changed_message_ids": report["exact_permutation_checks"]["changed_message_ids"],
            }
        ),
        flush=True,
    )


def train(out, device):
    cfg, _binding = verify(out)
    assert scipy.__version__ == cfg["scipy_version"]
    destination = out / "training"
    destination.mkdir(exist_ok=False)
    p, saved = get_models(cfg, device)
    original_hash = module_hash(p.base)
    data = load(cfg["dataset"], device, final=False)
    identity = two_step_identity(p, data, cfg, device)
    write_json(destination / "identity-equivalence.json", identity)
    optimiser = torch.optim.Adam([p.assignment], lr=cfg["producer_lr"])
    records = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for iteration in range(cfg["outer_updates"]):
        write_json(
            out / "status.json",
            {
                "stage": "training",
                "pid": os.getpid(),
                "iteration": iteration,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        p.refresh_mapping()
        before = p.audit_permutation()
        q, ids = query(data, cfg, 0, iteration)
        optimiser.zero_grad(set_to_none=True)
        loss, record = meta(p, data, q, cfg, 0, iteration, device)
        grad = p.assignment.grad
        assert grad is not None and torch.isfinite(grad).all()
        assert all(v.grad is None and not v.requires_grad for v in p.base.parameters())
        assert module_hash(p.base) == original_hash == saved["producer_hash"]
        norm = float(grad.norm())
        torch.nn.utils.clip_grad_norm_(
            [p.assignment], cfg["gradient_clip"], error_if_nonfinite=True
        )
        optimiser.step()
        p.refresh_mapping()
        after = p.audit_permutation()
        records.append(
            {
                "iteration": iteration,
                "query_indices": ids,
                "meta_loss": float(loss),
                "assignment_gradient_norm": norm,
                "before": before,
                "after": after,
                "meta_record": record,
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        write_json(destination / "training.json", records)
        if (iteration + 1) % 16 == 0:
            torch.save(
                {
                    "assignment": p.assignment.detach().cpu(),
                    "mapping": p.mapping.detach().cpu(),
                    "optimiser": optimiser.state_dict(),
                    "outer_updates": iteration + 1,
                    "frozen_G_hash": original_hash,
                    "binding_sha256": digest(out / "binding.json"),
                },
                destination / f"recovery-{iteration + 1}.pt",
            )
    assert {int(v["step"]) for v in optimiser.state.values()} == {cfg["outer_updates"]}
    write_json(
        out / "permutation.json",
        {
            "mapping": p.mapping.detach().cpu().tolist(),
            "inverse": torch.argsort(p.mapping).detach().cpu().tolist(),
            "selection": "Fixed final128outerupdates; no outcome-based checkpoint selection",
            "frozen_G_hash": original_hash,
            "outer_updates": cfg["outer_updates"],
            "outer_seed": 0,
            "training_binding_sha256": digest(out / "binding.json"),
            "assignment_checkpoint_sha256": digest(
                destination / f"recovery-{cfg['outer_updates']}.pt"
            ),
        },
    )
    write_json(
        out / "training-verification.json",
        {
            "passed": True,
            "frozen_G_unchanged_all_updates": True,
            "all_inner_query_forwards_exact_hard": True,
            "all256_mapping_audits_every_outer_update": True,
            "finite_assignment_gradient_all_updates": True,
            "nonzero_gradient_updates": sum(r["assignment_gradient_norm"] > 0 for r in records),
            "identity_equivalence": identity,
            "final_permutation": p.audit_permutation(),
            "updates": cfg["outer_updates"],
            "forward_calls": p.forward_calls,
            "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "elapsed_seconds": time.perf_counter() - started,
            "binding_sha256": digest(out / "binding.json"),
            "scope": "Full higher-order D unroll with STE assignment derivative; G0 frozen. Fixed final endpoint, including identity or failure to improve.",
        },
    )
    verify(out)
    write_json(
        out / "status.json",
        {
            "stage": "training_complete",
            "pid": os.getpid(),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("mode", choices=["prepare", "preflight", "train"])
    ap.add_argument("--config", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    runtime()
    if a.mode == "prepare":
        prepare(a.config, a.output)
    elif a.mode == "preflight":
        preflight(a.output, a.device)
    else:
        train(a.output, a.device)


if __name__ == "__main__":
    main()
