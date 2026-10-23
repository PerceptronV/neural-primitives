"""Auditable predicates matching the pinned upstream structural split rules."""

from .semantics import parse_program

FIRST_AND_MAP = frozenset(
    (
        "Head",
        "Last",
        "Take",
        "Drop",
        "Access",
        "Minimum",
        "Maximum",
        "Reverse",
        "Sort",
        "Sum",
        "Map",
    )
)


def belongs_to_structure(source, experiment, is_train):
    statements = parse_program(source).statements
    n = len(statements)
    names = [s.operation.token for s in statements]
    if experiment == "NONE":
        return 1 <= n <= 5
    if experiment == "LENGTH_GENERALIZATION":
        return 1 <= n <= 4 if is_train else n == 5
    if experiment == "COMPOSE_DIFFERENT_CONCEPTS":
        groups = [name in FIRST_AND_MAP for name in names]
        homogeneous = all(groups) or not any(groups)
        return 2 <= n <= 4 and (homogeneous if is_train else not homogeneous)
    if experiment == "SWITCH_CONCEPT_ORDER":
        expected = [not is_train] * (n // 2) + [is_train] * (n - n // 2)
        return 2 <= n <= 4 and [name in FIRST_AND_MAP for name in names] == expected
    if experiment == "COMPOSE_NEW_OP":
        if is_train:
            return (n == 1 and names == ["Scanl1"]) or (2 <= n <= 4 and "Scanl1" not in names)
        return 2 <= n <= 4 and "Scanl1" in names
    if experiment == "ADD_OP_FUNCTIONALITY":
        scans = [s.args[0].token for s in statements if s.operation.token == "Scanl1"]
        return 1 <= n <= 4 and (
            all(op in ("(-)", "(min)") for op in scans)
            if is_train
            else any(op in ("(+)", "(*)", "(max)") for op in scans)
        )
    raise ValueError(f"Unknown experiment {experiment!r}")
