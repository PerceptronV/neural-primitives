"""Minimum-cardinality exact phrase dictionaries for frozen hard programmes.

Each dictionary ID expands to a nonempty, fixed string of original symbol IDs.
All singleton fallbacks count. Fitting sees programmes only, never I/O labels.
The MILP uses one segmentation path per distinct programme and shared phrase
activation variables. All within-programme substrings are candidates.
"""
from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from numbers import Integral

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def _row(values):
    result = tuple(values)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v < 0
           for v in result):
        raise ValueError('Expected nonnegative integer symbol IDs, not soft values')
    return tuple(map(int, result))


class PhraseDictionary:
    """Frozen flat dictionary; encoding returns None for an uncovered programme."""

    def __init__(self, phrases):
        self.phrases = tuple(_row(p) for p in phrases)
        if any(not p for p in self.phrases) or len(set(self.phrases)) != len(self.phrases):
            raise ValueError('Dictionary phrases must be nonempty and distinct')

    def encode(self, programme):
        """Shortest segmentation, breaking ties lexicographically by dictionary IDs."""
        row = _row(programme)
        best = [None] * (len(row) + 1)
        best[-1] = ()
        for i in range(len(row) - 1, -1, -1):
            choices = []
            for k, phrase in enumerate(self.phrases):
                end = i + len(phrase)
                if row[i:end] == phrase and best[end] is not None:
                    choices.append((k,) + best[end])
            if choices:
                best[i] = min(choices, key=lambda x: (len(x), x))
        return best[0]

    def decode(self, encoded):
        ids = _row(encoded)
        if any(i >= len(self.phrases) for i in ids):
            raise ValueError('Unknown dictionary ID')
        return tuple(v for i in ids for v in self.phrases[i])

    def dumps(self):
        return json.dumps({'format': 'exact-phrase-dictionary-v1',
                           'phrases': self.phrases}, sort_keys=True).encode()

    @classmethod
    def loads(cls, payload):
        data = json.loads(payload)
        if data.get('format') != 'exact-phrase-dictionary-v1':
            raise ValueError('Unknown dictionary format')
        return cls(data['phrases'])


def count_rank_certificate(programmes):
    """Exact rational rank lower bound; independent rows form a small witness.

    For any valid dictionary, programme count matrix C = U H, where U counts
    dictionary uses and H counts original symbols in phrases. Hence rank(C)
    cannot exceed the number of dictionary entries, regardless of phrase length.
    """
    rows = sorted({_row(p) for p in programmes})
    alphabet = sorted({v for row in rows for v in row})
    counts = [[Counter(row)[v] for v in alphabet] for row in rows]
    basis = {}
    witness = []
    for index, counts_row in enumerate(counts):
        vector = list(map(Fraction, counts_row))
        for pivot in sorted(basis):
            factor = vector[pivot]
            vector = [v - factor * b for v, b in zip(vector, basis[pivot])]
        pivot = next((j for j, v in enumerate(vector) if v), None)
        if pivot is not None:
            scale = vector[pivot]
            basis[pivot] = [v / scale for v in vector]
            witness.append(index)
    return {'rank': len(basis), 'arithmetic': 'exact rational', 'alphabet': alphabet,
            'witness_programmes': [rows[i] for i in witness],
            'witness_count_matrix': [counts[i] for i in witness]}


def fit_dictionary(programmes, *, time_limit=60.0, solver_log=False, max_symbols=None):
    """Solve cardinality first, then minimise dictionary RHS size among optima.

    The secondary criterion is training-only and never changes the primary
    minimum. It avoids unnecessary macro complexity when singletons suffice.
    With max_symbols, instead maximise frequency-weighted training coverage
    within that vocabulary budget. Uncovered programmes remain explicit failures.
    A time-limited feasible incumbent is explicitly not labelled optimal.
    """
    frequencies = Counter(_row(p) for p in programmes)
    rows = sorted(frequencies)
    if max_symbols is not None and (isinstance(max_symbols, bool)
            or not isinstance(max_symbols, Integral) or max_symbols < 1):
        raise ValueError('max_symbols must be a positive integer')
    partial = max_symbols is not None
    if not rows or any(not row for row in rows):
        raise ValueError('Fitting requires nonempty programmes')
    phrases = sorted({row[i:j] for row in rows
                      for i in range(len(row)) for j in range(i + 1, len(row) + 1)})
    indices = {p: i for i, p in enumerate(phrases)}
    edges = [(r, i, j, indices[row[i:j]]) for r, row in enumerate(rows)
             for i in range(len(row)) for j in range(i + 1, len(row) + 1)]
    n = len(phrases)
    coverage_start = n + len(edges)
    variables = coverage_start + (len(rows) if partial else 0)
    rr, cc, vv, lower, upper = [], [], [], [], []

    def constraint(terms, lo, hi):
        k = len(lower)
        for col, value in terms:
            rr.append(k)
            cc.append(col)
            vv.append(value)
        lower.append(lo)
        upper.append(hi)

    for r, row in enumerate(rows):
        for position in range(len(row) + 1):
            terms = []
            for k, (er, i, j, _) in enumerate(edges):
                if er == r:
                    if i == position:
                        terms.append((n + k, 1))
                    if j == position:
                        terms.append((n + k, -1))
            balance = 1 if position == 0 else -1 if position == len(row) else 0
            if partial:
                terms.append((coverage_start + r, -balance))
                constraint(terms, 0, 0)
            else:
                constraint(terms, balance, balance)
    for k, (_, _, _, phrase) in enumerate(edges):
        constraint([(n + k, 1), (phrase, -1)], -np.inf, 0)

    def solve(cost):
        matrix = coo_matrix((vv, (rr, cc)), shape=(len(lower), variables)).tocsc()
        return milp(cost, integrality=np.ones(variables), bounds=Bounds(0, 1),
                    constraints=LinearConstraint(matrix, lower, upper),
                    options={'time_limit': time_limit, 'mip_rel_gap': 0.0, 'disp': solver_log})

    def details(result):
        return {'status': int(result.status), 'message': result.message,
                'objective': None if result.fun is None else float(result.fun),
                'lower_bound': (None if getattr(result, 'mip_dual_bound', None) is None
                                else float(result.mip_dual_bound)),
                'gap': (None if getattr(result, 'mip_gap', None) is None
                        else float(result.mip_gap))}

    primary_cost = np.zeros(variables)
    if partial:
        constraint([(i, 1) for i in range(n)], -np.inf, int(max_symbols))
        primary_cost[coverage_start:] = [-frequencies[row] for row in rows]
    else:
        primary_cost[:n] = 1
    primary = solve(primary_cost)
    if primary.x is None:
        raise RuntimeError(f'No feasible dictionary: {primary.message}')
    chosen = primary
    secondary = None
    size = int(np.sum(primary.x[:n] > .5))
    if primary.status == 0:
        if partial:
            target = round(-primary.fun)
            constraint([(coverage_start + r, frequencies[row]) for r, row in enumerate(rows)],
                       target, target)
        else:
            constraint([(i, 1) for i in range(n)], size, size)
        secondary_cost = np.zeros(variables)
        secondary_cost[:n] = [len(p) for p in phrases]
        secondary = solve(secondary_cost)
        if secondary.x is not None:
            chosen = secondary
    codec = PhraseDictionary([p for i, p in enumerate(phrases) if chosen.x[i] > .5])
    covered = []
    for row in rows:
        encoded = codec.encode(row)
        if encoded is None:
            if not partial:
                raise RuntimeError('Solver dictionary failed independent exact reconstruction')
        else:
            if codec.decode(encoded) != row:
                raise RuntimeError('Solver dictionary failed independent exact reconstruction')
            covered.append(row)
    covered_episodes = sum(frequencies[row] for row in covered)
    if partial and primary.status == 0 and covered_episodes != round(-primary.fun):
        raise RuntimeError('Coverage disagrees with solver objective')
    certificate = count_rank_certificate(rows)
    report = {'distinct_programmes': len(rows), 'candidate_phrases': n,
              'objective': 'maximum covered episodes' if partial else 'minimum vocabulary',
              'max_symbols': None if max_symbols is None else int(max_symbols),
              'training_episodes': sum(frequencies.values()),
              'covered_training_episodes': covered_episodes,
              'dropped_training_programmes': [
                  {'programme': row, 'episodes': frequencies[row]}
                  for row in rows if row not in covered],
              'segmentation_edges': len(edges), 'dictionary_size': len(codec.phrases),
              'primary': details(primary),
              'secondary': None if secondary is None else details(secondary),
              'secondary_objective': 'minimum total expanded dictionary length',
              'solver_proved_optimal': primary.status == 0,
              'count_rank_certificate': certificate,
              'rank_proved_optimal': not partial and certificate['rank'] == len(codec.phrases)}
    return codec, report
