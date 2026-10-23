"""Pinned structural sampling, followed by fresh program-conditioned six-pair episodes."""

import random
from collections import Counter
from contextlib import nullcontext
from multiprocessing import get_context

from ..base import Episode, EpisodeSource, EvaluatorRecord, Pair, value_from_json
from ..randomness import isolated_random, seed_for
from ._vendor.exedec.tasks import experiment as exp_module
from ._vendor.exedec.tasks.deepcoder import old_sample_random, sample_random
from .semantics import canonicalise, dsl, execute, input_signature
from .structure import belongs_to_structure

EXPERIMENTS = tuple(
    e.name
    for e in exp_module.Experiment
    if e.name
    in (
        "NONE",
        "LENGTH_GENERALIZATION",
        "COMPOSE_DIFFERENT_CONCEPTS",
        "SWITCH_CONCEPT_ORDER",
        "COMPOSE_NEW_OP",
        "ADD_OP_FUNCTIONALITY",
    )
)


def sample_tasks(
    experiment, is_train, num_programs=16, num_examples=6, canonical_variable_order=None
):
    """Writer's task-generation logic, excluding TensorFlow and decomposition traces.

    COMPOSE_NEW_OP requests floor(n/4) isolated Scanl1 tasks, as upstream does.
    The caller rejects undersized search batches, matching write_data.main.
    """
    if num_programs < 4:
        raise ValueError(
            "A search batch must request at least four programs for Scanl1 enrichment."
        )
    experiment = exp_module.Experiment[experiment]
    if canonical_variable_order is None:
        canonical_variable_order = not is_train
    num_inputs = random.randint(1, 2)
    variables = []
    while len(variables) < num_inputs:
        variables.append(
            old_sample_random.random_new_variable(variables, ordered=canonical_variable_order)
        )
    inputs = old_sample_random.random_inputs(num_examples=num_examples, num_inputs=num_inputs)
    programs = sample_random.sample_programs_experiment(
        example_inputs=inputs,
        input_variables=variables,
        experiment=experiment,
        is_train=is_train,
        canonical_variable_order=canonical_variable_order,
        reject_dead_code=True,
        reject_redundant_code=True,
        reject_duplicate_output=True,
        reject_constant_output=True,
        num_programs=num_programs,
    )
    tasks = [
        dsl.ProgramTask(program, [dsl.Example(x, program.run(x).get_output()) for x in inputs])
        for program in programs
    ]
    if is_train and experiment == exp_module.Experiment.COMPOSE_NEW_OP:
        num_new = num_programs // 4
        num_keep = num_programs - num_new
        if len(tasks) > num_keep:
            tasks = random.sample(tasks, num_keep)
        for _ in range(num_new):
            tasks.append(
                old_sample_random.random_task(
                    num_examples=num_examples,
                    num_inputs=num_inputs,
                    num_statements=1,
                    is_train=True,
                    canonical_variable_order=canonical_variable_order,
                    experiment=experiment,
                    operations=dsl.OPERATIONS_ONLY_SCAN,
                    lambdas=dsl.LAMBDAS,
                )
            )
    random.shuffle(tasks)
    return tasks


def _seeded_tasks(seed, experiment, is_train, num_programs, canonical_variable_order):
    with isolated_random(seed):
        tasks = sample_tasks(
            experiment, is_train, num_programs, canonical_variable_order=canonical_variable_order
        )
    # Lambda-bearing upstream program objects cannot be pickled between workers.
    return [
        (
            str(t.program),
            t.examples[0].inputs,
            len(t.program.statements),
            len(t.program.statements) == 1 and t.program.statements[0].operation.token == "Scanl1",
        )
        for t in tasks
    ]


class DeepCoderSource(EpisodeSource):
    domain = "deepcoder"

    def __init__(
        self,
        experiment,
        programs_per_search=16,
        max_input_batches=200,
        max_empty_searches=100,
        workers=1,
    ):
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown DeepCoder experiment {experiment!r}")
        if programs_per_search < 4:
            raise ValueError("programs_per_search must be at least four.")
        if workers < 1:
            raise ValueError("At least one generation worker is required.")
        self.workers = workers
        self.experiment = experiment
        self.programs_per_search = programs_per_search
        self.max_input_batches = max_input_batches
        self.max_empty_searches = max_empty_searches
        self.counters = Counter()
        self.configuration = {
            "programs_per_search": programs_per_search,
            "max_input_batches": max_input_batches,
            "max_empty_searches": max_empty_searches,
            "workers": workers,
            "sampling_examples_per_search": 6,
            "max_program_arity": 2,
            "max_list_length": 5,
            "integer_bound": 50,
            "undersized_search_policy": "reject_entire_batch",
            "canonical_variable_order": "false for train_fit/train_outer_query; true otherwise",
        }

    def _fresh_pairs(self, program, original_inputs):
        types = [int if kind == "int" else list for kind in input_signature(original_inputs)]
        pairs, used = [], set()
        for _ in range(self.max_input_batches):
            proposed = old_sample_random.random_inputs(
                num_examples=6, num_inputs=len(types), types=types
            )
            for values in proposed:
                values = tuple(value_from_json(v) for v in values)
                if values in used:
                    self.counters["duplicate_conditioned_input"] += 1
                    continue
                used.add(values)
                output = execute(program, values)
                self.counters["conditioned_input_proposals"] += 1
                if output is None:
                    self.counters["invalid_conditioned_execution"] += 1
                    continue
                pairs.append(Pair(values, output))
                if len(pairs) == 6:
                    random.shuffle(
                        pairs
                    )  # random choice depends on neither target values nor losses
                    return tuple(pairs)
        self.counters["insufficient_six_valid_inputs"] += 1
        return None

    def candidates(self, partition, shard=0):
        if partition == "test_published":
            raise ValueError("Use published_folds for unchanged released tests.")
        if partition == "test_ood" and self.experiment == "NONE":
            raise ValueError("NONE has no structural OOD partition.")
        is_train = partition != "test_ood"
        canonical_variable_order = not partition.startswith("train_")
        search = 0
        empty = 0
        executor_context = (
            get_context("spawn").Pool(processes=self.workers) if self.workers > 1 else nullcontext()
        )
        with executor_context as executor:
            pending = {}

            def submit(index):
                seed = seed_for(
                    self.domain, self.experiment, partition, shard, index, "source_search"
                )
                return executor.apply_async(
                    _seeded_tasks,
                    (
                        seed,
                        self.experiment,
                        is_train,
                        self.programs_per_search,
                        canonical_variable_order,
                    ),
                )

            if executor is not None:
                pending = {i: submit(i) for i in range(self.workers)}
            while True:
                if executor is None:
                    seed = seed_for(
                        self.domain, self.experiment, partition, shard, search, "source_search"
                    )
                    tasks = _seeded_tasks(
                        seed,
                        self.experiment,
                        is_train,
                        self.programs_per_search,
                        canonical_variable_order,
                    )
                else:
                    tasks = pending.pop(search).get()
                    pending[search + self.workers] = submit(search + self.workers)
                self.counters["searches"] += 1
                self.counters["source_tasks"] += len(tasks)
                if len(tasks) < self.programs_per_search:
                    empty += 1
                    self.counters["undersized_search"] += 1
                    self.counters["discarded_source_tasks"] += len(tasks)
                    if not tasks:
                        self.counters["empty_search"] += 1
                    if empty >= self.max_empty_searches:
                        raise RuntimeError(
                            "Upstream sampler repeatedly yielded undersized batches; inspect counters."
                        )
                    search += 1
                    continue
                empty = 0
                for candidate, (
                    source,
                    original_inputs,
                    statement_count,
                    isolated_scan,
                ) in enumerate(tasks):
                    canonical = canonicalise(source)
                    if not belongs_to_structure(canonical, self.experiment, is_train):
                        raise RuntimeError(
                            "Pinned sampler produced a structurally invalid source program."
                        )
                    record = search * self.programs_per_search + candidate
                    seed = seed_for(self.domain, self.experiment, partition, shard, record)
                    with isolated_random(seed):
                        pairs = self._fresh_pairs(canonical, original_inputs)
                    if pairs is None:
                        continue
                    identifier = f"deepcoder/{self.experiment}/{partition}/{shard}/{record}"
                    episode = Episode(identifier, partition, pairs[:3], pairs[3:])
                    metadata = EvaluatorRecord(
                        identifier,
                        canonical,
                        {
                            "statement_count": statement_count,
                            "input_signature": input_signature(pairs[0].x),
                            "seed": seed,
                            "source_search": search,
                            "source_candidate": candidate,
                            "isolated_scan": isolated_scan,
                        },
                    )
                    yield episode, metadata
                search += 1
