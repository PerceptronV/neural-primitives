"""Finite code interventions preserve capacity and distinguish naming from structure."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from language_regularisation.common.interfaces import Program


def rename_symbols(program, permutation):
    program.validate()
    if program.channel != "discrete":
        raise ValueError("Symbol renaming requires a discrete channel")
    permutation = torch.as_tensor(permutation, device=program.values.device)
    v = program.values.shape[-1]
    if sorted(permutation.tolist()) != list(range(v)):
        raise ValueError("Symbol map is not bijective")
    ids = permutation[program.ids]
    return Program(torch.nn.functional.one_hot(ids, v).to(program.values), program.mask.clone())


def remove_code(program):
    values = torch.zeros_like(program.values)
    if program.channel == "discrete":
        values[..., 0] = 1
    # Constant full-length mask removes variable-length goal information as well.
    return Program(values, torch.ones_like(program.mask), program.channel)


def swap_slots(program, a, b):
    values = program.values.clone()
    mask = program.mask.clone()
    values[:, [a, b]] = values[:, [b, a]]
    mask[:, [a, b]] = mask[:, [b, a]]
    return Program(values, mask, program.channel)


class WholeProgramRecoder:
    """Train-catalogue bijection within each active length; unseen codes fail."""

    def __init__(self, program, seed):
        program.validate()
        if program.channel != "discrete":
            raise ValueError("Whole-program recoding requires hard codes")
        if not program.mask[:, 0].all() or (~program.mask[:, :-1] & program.mask[:, 1:]).any():
            raise ValueError("Recoding requires nonempty prefix masks")
        groups = {}
        for row, mask in zip(program.ids.cpu().tolist(), program.mask.cpu().tolist()):
            code = tuple(token for token, active in zip(row, mask) if active)
            groups.setdefault(len(code), set()).add(code)
        rng = np.random.default_rng(seed)
        self.mapping = {}
        for length in sorted(groups):
            codes = sorted(groups[length])
            target = [codes[i] for i in rng.permutation(len(codes))]
            self.mapping.update(zip(codes, target))
        self.vocab = program.values.shape[-1]
        self.slots = program.values.shape[1]

    def covers(self, program):
        program.validate()
        if program.channel != "discrete" or program.values.shape[1:] != (self.slots, self.vocab):
            raise ValueError("Recoding channel changed")
        return [
            tuple(row[mask].tolist()) in self.mapping
            for row, mask in zip(program.ids.cpu(), program.mask.cpu())
        ]

    def __call__(self, program):
        if not all(self.covers(program)):
            raise ValueError("Code outside finite training recoding catalogue")
        ids = program.ids.clone()
        for i, (row, mask) in enumerate(zip(program.ids.cpu(), program.mask.cpu())):
            target = self.mapping[tuple(row[mask].tolist())]
            ids[i, : len(target)] = torch.tensor(target, device=ids.device)
        return Program(
            torch.nn.functional.one_hot(ids, self.vocab).to(program.values), program.mask.clone()
        )


def code_statistics(program):
    program.validate()
    if program.channel != "discrete":
        raise ValueError("Discrete usage statistics required")
    ids = program.ids.detach().cpu().numpy()
    mask = program.mask.cpu().numpy()
    frequencies = np.bincount(ids[mask], minlength=program.values.shape[-1])
    p = frequencies / max(frequencies.sum(), 1)
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    codes = [tuple(row[m]) for row, m in zip(ids, mask)]
    return {
        "token_counts": frequencies.tolist(),
        "marginal_token_entropy_bits": entropy,
        "unique_codes": len(set(codes)),
        "records": len(codes),
        "mean_length": float(mask.sum(-1).mean()),
        "nominal_fixed_length_bits": program.values.shape[1] * math.log2(program.values.shape[2]),
    }


def vocabulary_aligned_drift(before, after, vocab):
    a = np.asarray(before)
    b = np.asarray(after)
    if a.shape != b.shape:
        raise ValueError("Fixed probes must have equal shape")
    counts = np.zeros((vocab, vocab), dtype=np.int64)
    np.add.at(counts, (a.reshape(-1), b.reshape(-1)), 1)
    rows, cols = linear_sum_assignment(-counts)
    inverse = np.arange(vocab)
    inverse[cols] = rows
    return {
        "raw_token_change": float((a != b).mean()),
        "aligned_token_change": float((a != inverse[b]).mean()),
        "raw_program_change": float(np.any(a != b, axis=-1).mean()),
        "aligned_program_change": float(np.any(a != inverse[b], axis=-1).mean()),
        "inverse_renaming": inverse.tolist(),
    }
