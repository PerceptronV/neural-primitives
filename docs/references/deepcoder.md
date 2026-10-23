# DeepCoder source research, 22 October 2026

Clone: /private/tmp/language_regularisation_references/deepcoder
URL: https://github.com/google-deepmind/exedec
Pinned commit: ef046ce2cc3fcd024e32f5dfe00e69700dac82ed
Licence: Apache-2.0 (retain headers and LICENSE when vendoring).

The official interpreter and structural sampler need absl-py but not TensorFlow, NumPy or JAX; those heavier dependencies enter the writer/model stack. A small package adapter can import vendored unmodified DSL, old_sample_random, sample_random, and experiment modules. Initialise Abseil flags before DSL access. Import names require the exedec package root even though the clone was named deepcoder.

The 6 released JSONL files each contain exactly 1,000 records with index, inputs, outputs, program; every record has 3 pairs. These records include source programs as evaluator metadata and string I/O with variable names.

Semantic traps: integer division is Python floor division, including negative operands; intermediate overflow returns None, never clips; empty Scanl1 gives []; empty Head/Last/Minimum/Maximum fail; empty Sum gives 0; ZipWith truncates to shorter list; Access forbids negative indices; Take/Drop use Python slicing (including negative indices if computed). Scalars must not be confused with singleton lists. validate_result does not enforce list length, so input-bound enforcement belongs in the adapter.

Sampling: old_sample_random.random_inputs always has at least one list; scalar inputs uniform 0..max_list_length; each input's list integer/length range is sampled and shared across all examples. At bound 50, integer range options include 0..4, 0..9, -10..10, -50..50. At length 5, length-range options are 1..3 and 0..5. Inputs deduplicate within each sample batch.

sample_random.sample_programs_experiment searches both training/test structures, rejects dead statements (unused inputs allowed), redundant intermediate outputs, duplicates and constant outputs across the sample examples. It retains shortest representative per observed output vector and excludes test programs with an equal-or-shorter training representative; early stopping and length balancing affect distribution. Preserve this sampler, not just structural predicates.

SWITCH training: higher-order excluding Map first, then first-order plus Map, split at floor(statement_count/2). Test reverses groups. COMPOSE_NEW_OP enrichment occurs in write_data.generate_tasks_for_experiment, NOT sample_random: num_new=num_programs//4 isolated Scanl1 samples, at most remaining quota of no-Scanl1 programs. The outer writer discards an entire search batch if fewer than the requested number of programs were produced, so complete source batches retain the exact floor(n/4) isolated-operation allocation. The adapter preserves that rejection and logs later episode-level filtering. ADD_OP_FUNCTIONALITY restricts training Scanl1 lambdas to minus/min; test must include plus/multiply/max. Training and validation use is_train=True; this project's test_id also needs True.

The writer makes both entire-program and decomposition TFRecords. Only whole-program I/O is eligible learner input; decomposition states and source text must remain evaluator-only. Extension to six pairs should use fresh valid program-conditioned input sampling and reject insufficient distinct inputs. Record source/input exclusions and rejected counters. Published tests remain unchanged and receive leave-one-out evaluation.

Checksums:
ADD_OP_FUNCTIONALITY.jsonl 814a7c6114c6efb276a92eef63c4feeda412c52acd65caa41825c09ca456710a
COMPOSE_DIFFERENT_CONCEPTS.jsonl 0acdb1d9a502278ea6f3d2ec92db1b903e849464af4b9a078cdbc801f1457cb5
COMPOSE_NEW_OP.jsonl cb3159d22cf3e8e7567cc5c1339e5a94f5bb75177de23cee8323480aa45a7d02
LENGTH_GENERALIZATION.jsonl 5230506b594069f48d52658fb78647e0d79e1178d3c01ab7aefdd135791f0c77
NONE.jsonl 285a425c3a63bde4c860631a3cebff642ff57e06c012a29b08daaa676441366a
SWITCH_CONCEPT_ORDER.jsonl 6050bc79613d6fd33ed0fc783a25ea60189a5ce6e40fc842bc20bfd3291ed537
