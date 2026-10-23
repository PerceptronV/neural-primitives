"""Evaluator-only factor probes; never a training objective or supplied symbol semantics."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class FactorProbe:
    slots: tuple[int, ...]
    predictions: tuple[tuple[int, ...], ...]
    training_partition: str

    def predict(self, codes):
        codes = np.asarray(codes, dtype=int)
        result = []
        for slot, table in zip(self.slots, self.predictions):
            index = codes[:, slot]
            if (index < 0).any() or (index >= len(table)).any():
                raise ValueError("Code outside fitted alphabet")
            result.append(np.asarray(table)[index])
        return np.stack(result, axis=-1)


def fit_factor_probe(codes, factors, *, alphabet, partition):
    if partition not in {"train_fit", "val_id"}:
        raise ValueError("Factor interpretation must be fixed before final OOD evaluation")
    codes = np.asarray(codes, dtype=int)
    factors = np.asarray(factors, dtype=int)
    if (
        codes.ndim != 2
        or factors.ndim != 2
        or len(codes) != len(factors)
        or len(codes) == 0
        or codes.shape[1] < 1
    ):
        raise ValueError("Factor matching requires nonempty aligned codes and factors")
    if alphabet < 1 or (codes < 0).any() or (codes >= alphabet).any() or (factors < 0).any():
        raise ValueError("Factor probe values outside the declared alphabet or factor range")
    scores = np.zeros((factors.shape[1], codes.shape[1]))
    tables = {}
    for f in range(factors.shape[1]):
        for slot in range(codes.shape[1]):
            table = []
            for symbol in range(alphabet):
                values = factors[codes[:, slot] == symbol, f]
                table.append(int(np.bincount(values).argmax()) if len(values) else -1)
            tables[f, slot] = tuple(table)
            scores[f, slot] = (np.asarray(table)[codes[:, slot]] == factors[:, f]).mean()
    if codes.shape[1] >= factors.shape[1]:
        rows, cols = linear_sum_assignment(-scores)
        assignment = dict(zip(rows, cols))
        slots = tuple(int(assignment[f]) for f in range(factors.shape[1]))
    else:
        # A holistic one-slot identifier can still predict several factors; do not
        # declare the capacity sweep unanalysable solely for having fewer slots.
        slots = tuple(int(i) for i in scores.argmax(1))
    return FactorProbe(slots, tuple(tables[f, slot] for f, slot in enumerate(slots)), partition)


def category_code_diagnostics(codes, category_ids):
    codes = [tuple(row) for row in np.asarray(codes).tolist()]
    if len(codes) != len(category_ids):
        raise ValueError("Aligned categories required")
    by_category = {}
    by_code = {}
    for code, category in zip(codes, category_ids):
        by_category.setdefault(str(category), []).append(code)
        by_code.setdefault(code, set()).add(str(category))
    agreement = {}
    for category, values in by_category.items():
        n = len(values)
        counts = {x: values.count(x) for x in set(values)}
        agreement[category] = (
            sum(k * (k - 1) for k in counts.values()) / (n * (n - 1)) if n > 1 else None
        )
    return {
        "augmentation_pair_agreement": agreement,
        "codes_shared_by_categories": [
            {"code": list(code), "categories": sorted(categories)}
            for code, categories in by_code.items()
            if len(categories) > 1
        ],
        "codes_per_category": {c: len(set(v)) for c, v in by_category.items()},
        "interpretation": "Code reuse and collisions, not a claim of causal compositionality",
    }
