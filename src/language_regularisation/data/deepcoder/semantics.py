"""The pinned ExeDec interpreter is authoritative; no rewritten arithmetic."""

from functools import lru_cache

from absl import flags

from ..base import value_from_json
from ._vendor.exedec.tasks.deepcoder import deepcoder_dsl as dsl

# The registered domain fixes these values. Abseil otherwise refuses access before parse.
if not flags.FLAGS.is_parsed():
    flags.FLAGS(["language_regularisation"], known_only=True)
flags.FLAGS["deepcoder_max_int"].value = 50
flags.FLAGS["deepcoder_max_list_length"].value = 5


@lru_cache(maxsize=65536)
def parse_program(source):
    return dsl.Program.from_str(source)


def canonicalise(source):
    program = parse_program(source)
    names = {v: f"x{i}" for i, v in enumerate(program.get_variables())}
    return " ".join(names.get(token, token) for token in program.tokenize())


def execute(source, inputs):
    """Return a typed value or None for invalid execution. Source never enters learners."""
    inputs = [list(v) if isinstance(v, tuple) else v for v in inputs]
    if any(not dsl.validate_result(v) for v in inputs):
        return None
    try:
        state = parse_program(source).run(inputs)
    except dsl.RunError:
        return None
    return None if state is None else value_from_json(state.get_output())


def input_signature(inputs):
    return tuple("int" if type(v) is int else "list" for v in inputs)
