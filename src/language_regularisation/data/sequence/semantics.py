"""Seq-v1 evaluator semantics. No neural model imports this operation library."""

import json
from dataclasses import dataclass
from functools import lru_cache

LENGTH = 20
MODULUS = 100


@dataclass(frozen=True, order=True)
class NormalForm:
    permutation: tuple[int, ...] = tuple(range(LENGTH))
    increment: int = 0

    def __post_init__(self):
        if sorted(self.permutation) != list(range(LENGTH)) or not 0 <= self.increment < MODULUS:
            raise ValueError("Invalid Seq-v1 normal form.")

    def __call__(self, values):
        if len(values) != LENGTH or any(type(x) is not int or not 0 <= x < MODULUS for x in values):
            raise ValueError("Seq-v1 requires twenty integers in 0..99.")
        return tuple((values[i] + self.increment) % MODULUS for i in self.permutation)

    def after(self, inner):
        """Return self(inner(x)); composition order is explicit."""
        return NormalForm(
            tuple(inner.permutation[i] for i in self.permutation),
            (inner.increment + self.increment) % MODULUS,
        )

    @property
    def identifier(self):
        return json.dumps([self.permutation, self.increment], separators=(",", ":"))


def rotation(k):
    return NormalForm(tuple((i + k) % LENGTH for i in range(LENGTH)))


@lru_cache(maxsize=1)
def library():
    ops = {f"R{k}": rotation(k) for k in range(1, 10)}
    ops["V"] = NormalForm(tuple(reversed(range(LENGTH))))
    ops.update({f"I{k}": NormalForm(increment=k) for k in range(1, 10)})
    ops["P"] = NormalForm(tuple(i ^ 1 for i in range(LENGTH)))
    ops["E"] = NormalForm(tuple(range(0, LENGTH, 2)) + tuple(range(1, LENGTH, 2)))
    ops["H"] = NormalForm(tuple(reversed(range(5))) + tuple(range(5, LENGTH)))
    ops["T"] = NormalForm(tuple(range(15)) + tuple(reversed(range(15, LENGTH))))
    return ops


@lru_cache(maxsize=5)
def enumerate_normal_forms(max_depth=4):
    """Breadth-first exact enumeration records the minimum depth and one witness."""
    if not 0 <= max_depth <= 4:
        raise ValueError("The registered Seq-v1 domain enumerates depths zero through four.")
    found = {NormalForm(): (0, ())}
    frontier = [NormalForm()]
    for depth in range(1, max_depth + 1):
        new = []
        for inner in frontier:
            witness = found[inner][1]
            for name, operation in library().items():
                result = operation.after(inner)
                if result not in found:
                    found[result] = (depth, witness + (name,))
                    new.append(result)
        frontier = new
    return found


def order_sensitive(witness):
    """A witness is order-sensitive if at least two constituent operations fail to commute."""
    ops = [library()[name] for name in witness]
    return any(a.after(b) != b.after(a) for a in ops for b in ops)
