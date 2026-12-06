"""NumPy-only rescoring and causal-disagreement audit of saved replication outputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import write_json


def apply(x, form):
    return (x[:, form['permutation']] + form['offset']) % 100


def count(prediction, target):
    return int(np.all(prediction == target, axis=-1).sum())


def audit(directory):
    summary = json.loads((directory / 'summary.json').read_text())
    request = json.loads((directory / 'request.json').read_text())
    inputs = np.load(directory / 'inputs.npz')
    predictions = np.load(directory / 'predictions.npz')
    comparisons = 0
    errors = []

    def check(key, target, score):
        nonlocal comparisons
        prediction = predictions[key]
        actual = count(prediction, target) / len(target)
        token = float((prediction == target).mean())
        comparisons += 1
        if abs(actual - score['list_accuracy']) > 1e-12 or abs(token - score['token_accuracy']) > 1e-12:
            errors.append({'key': key, 'list_accuracy': actual, 'token_accuracy': token})

    for token, row in summary['symbols'].items():
        for distribution, score in row['scores'].items():
            check(f'symbol_{token}_{distribution}', apply(inputs[distribution], row['form']), score)
    macros = request['task_macros_for_annotation_only']
    for name, row in summary['task_macros'].items():
        for distribution in ('iid', 'binary', 'constants'):
            target = apply(inputs[distribution], macros[name])
            for condition in ('soft', 'hard_each'):
                check(f'macro_{name}_{distribution}_{condition}', target, row['scores'][f'{distribution}_{condition}'])
    protocol_rows = []
    for row in summary['protocols']:
        if not row['conditions']:
            continue
        prefix, suffix = row['prefix'], row['suffix']
        target = apply(inputs['iid'], row['fit'])
        for condition, values in row['conditions'].items():
            check(f'pair_{prefix}_{suffix}_{condition}', target, values['fitted_function'])
        native = predictions[f'pair_{prefix}_{suffix}_native']
        hard = predictions[f'pair_{prefix}_{suffix}_hard']
        protocol_rows.append({'prefix': prefix, 'suffix': suffix,
                              'calibration_qualified': row['identity_protocol_candidate'],
                              'heldout_lists': len(native),
                              'native_hard_output_disagreement_count': int(np.any(native != hard, axis=-1).sum()),
                              'hard_input_modals_preserved': row['conditions']['hard']['modal_preserved_vs_prefix'],
                              'tag_integer': row['tag_integer'], 'epsilon': row['epsilon'],
                              'correct_counts': {c: count(predictions[f'pair_{prefix}_{suffix}_{c}'], target)
                                                 for c in row['conditions']},
                              'tag_input_modals_preserved': row['conditions']['fixed_tag']['modal_preserved_vs_prefix']})
    x = predictions['composition_input']
    for row in summary['composition']['rows']:
        a, b = row['first'], row['second']
        target = apply(apply(x, macros[a]), macros[b])
        for condition in ('soft', 'boundary_hard', 'every_token_hard'):
            check(f'composition_{a}_{b}_{condition}', target, row[condition])
    qualified = [r for r in protocol_rows if r['calibration_qualified']]
    report = {'source_sha256': checksum(__file__), 'summary_sha256': checksum(directory / 'summary.json'),
              'prediction_sha256': checksum(directory / 'predictions.npz'), 'comparisons': comparisons,
              'errors': errors, 'active_symbols': request['active_symbols'],
              'calibration_competent_tasks': summary['composition']['eligible'],
              'all_heldout_pairs': protocol_rows, 'qualified_pairs': qualified,
              'all_heldout_native_hard_disagreements': sum(r['native_hard_output_disagreement_count'] for r in protocol_rows),
              'all_heldout_pair_list_evaluations': sum(r['heldout_lists'] for r in protocol_rows),
              'all_heldout_pairs_with_any_counterexample': sum(r['native_hard_output_disagreement_count'] > 0 for r in protocol_rows),
              'qualified_tag_modal_preservation_rates': sorted(set(r['tag_input_modals_preserved'] for r in qualified)),
              'qualified_native_hard_disagreements': sum(r['native_hard_output_disagreement_count'] for r in qualified),
              'qualified_pair_list_evaluations': sum(r['heldout_lists'] for r in qualified),
              'qualified_correct_counts': {c: sum(r['correct_counts'][c] for r in qualified)
                                           for c in ('native', 'hard', 'fixed_tag', 'uniform')},
              'scope': 'Pair-list counts reuse inputs across pairs and are not independent Bernoulli trials. Calibration-qualified pairs were selected without held-out outcomes. Disagreement is state-abstraction fidelity, not task accuracy.'}
    write_json(directory / 'independent-audit.json', report)
    print(json.dumps({k: report[k] for k in ['comparisons','errors','active_symbols','calibration_competent_tasks','qualified_native_hard_disagreements','qualified_pair_list_evaluations','qualified_correct_counts']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    audit(parser.parse_args().directory)
