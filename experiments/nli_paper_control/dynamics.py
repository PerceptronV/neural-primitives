"""Read-only generator reassignment and fixed-state interpreter behaviour probes."""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import write_json


def reuse_coefficient(config, update):
    schedule = config.get('reuse_schedule')
    if schedule is None:
        return float(config['reuse_weight'])
    if schedule['strategy'] != 'linear':
        raise ValueError('Reuse schedule must be linear')
    start, end = float(schedule['start']), float(schedule['end'])
    begin, finish = schedule['start_update'], schedule['end_update']
    if not (np.isfinite(start) and np.isfinite(end) and 0 <= start <= end and
            isinstance(begin, int) and isinstance(finish, int) and 0 <= begin < finish):
        raise ValueError('Invalid reuse schedule')
    fraction = min(max((update - begin) / (finish - begin), 0.), 1.)
    return start + (end - start) * fraction


def gradient_balance(nll, reuse, producer, coefficient):
    parameters = list(producer.parameters())
    left = torch.autograd.grad(nll, parameters, retain_graph=True, allow_unused=True)
    right = torch.autograd.grad(reuse, parameters, retain_graph=True, allow_unused=True)
    zero = nll.new_zeros(())
    ln = sum((g.square().sum() for g in left if g is not None), zero).sqrt()
    rn = sum((g.square().sum() for g in right if g is not None), zero).sqrt()
    dot = sum(((a * b).sum() for a, b in zip(left, right)
               if a is not None and b is not None), zero)
    return {'generator_nll_gradient_norm': float(ln),
            'generator_reuse_gradient_norm_unweighted': float(rn),
            'generator_reuse_gradient_norm_weighted': float(rn * coefficient),
            'reuse_to_nll_gradient_ratio': float(rn * coefficient / ln.clamp_min(1e-30)),
            'nll_reuse_gradient_cosine': float(dot / (ln * rn).clamp_min(1e-30))}


@torch.no_grad()
def one_step(interpreter, states, symbols, temperature=1.):
    """One complete candidate/skip transition on explicitly fixed soft states."""
    if interpreter.training:
        raise ValueError('Behaviour probes require eval mode')
    controls = F.one_hot(symbols, interpreter.config.alphabet_size).to(states)
    hidden = interpreter.positions(states @ interpreter.embedding)
    control = interpreter.control(controls)[:, None, :]
    for layer in interpreter.transition:
        hidden = layer(hidden, memory=control)
    candidate = (interpreter.readout(hidden) / temperature).softmax(-1)
    skip = interpreter.control.skip_probability(controls)[:, None, None]
    return skip * states + (1 - skip) * candidate


def behavioural_distance(previous, current):
    """Per-symbol Jensen-Shannon divergence in bits and modal-output disagreement."""
    middle = (previous + current) * .5
    eps = 1e-30
    js = .5 * (previous * (previous.clamp_min(eps).log2() - middle.clamp_min(eps).log2())
               + current * (current.clamp_min(eps).log2() - middle.clamp_min(eps).log2()))
    changed = previous.argmax(-1).ne(current.argmax(-1))
    return {'js_bits': js.sum(-1).mean((1, 2)).clamp_min(0),
            'position_change': changed.float().mean((1, 2)),
            'whole_state_change': changed.any(-1).float().mean(1)}


class DynamicsProbe:
    """Fixed training-only probes; no optimiser, RNG draws or model mutations.

    Meanings are measured at interpreter temperature1 to separate weight changes
    from annealing. Cross-checkpoint compatibility also uses temperature1 and hard
    programmes. Probe states contain raw one-hot lists and fixed soft mixtures.
    """

    def __init__(self, arrays, config, output, *, device):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.device = device
        self.temperature = float(config.get('interpreter_temperature', 1.))
        rng = np.random.default_rng(config['seed'])
        indices = rng.choice(len(arrays['x']), config['episodes'], replace=False)
        self.x = arrays['x'][torch.as_tensor(indices, device=arrays['x'].device)].to(device).long()+1
        self.y = arrays['y'][torch.as_tensor(indices, device=arrays['y'].device)].to(device).long()+1
        self.raw_count = config['raw_states']
        if self.raw_count < 1 or self.raw_count > len(indices):
            raise ValueError('raw_states must fit the probe episode count')
        self.previous = None
        np.savez_compressed(self.output / 'evidence.npz', training_indices=indices,
                            x=self.x.cpu().numpy(), y=self.y.cpu().numpy())
        write_json(self.output / 'config.json', {**config, 'state_bank':
                   'raw one-hot query lists plus 50/50 mixtures with their one-position rotations',
                   'cross_checkpoint_temperature': self.temperature,
                   'selection': 'training examples only; no probe target enters generator'})

    @torch.no_grad()
    def _predict(self, interpreter, codes):
        q = self.x[:, 3]
        v = F.one_hot(codes.to(self.device), interpreter.config.alphabet_size).float()
        p = Program(v, torch.ones(v.shape[:2], device=self.device, dtype=torch.bool),
                    interpreter.config.channel)
        return interpreter(q, p).argmax(-1).cpu()

    @torch.no_grad()
    def observe(self, generator, interpreter, update):
        modes = generator.training, interpreter.training
        original_config = interpreter.config
        generator.eval()
        interpreter.eval()
        interpreter.config = replace(original_config, temperature=self.temperature)
        try:
            ids = generator(self.x[:, :3], self.y[:, :3]).values.argmax(-1).cpu()
            uses = torch.bincount(ids.flatten(), minlength=generator.config.alphabet_size)
            raw = F.one_hot(self.x[:self.raw_count, 3],
                            interpreter.config.observation_vocab).to(interpreter.embedding)
            states = torch.cat((raw, .5 * raw + .5 * raw.roll(1, dims=1)))
            fingerprints = []
            # All symbols, independent of their current frequency; bound activation memory.
            for symbol in range(generator.config.alphabet_size):
                symbols = torch.full((len(states),), symbol, device=self.device, dtype=torch.long)
                fingerprints.append(one_step(interpreter, states, symbols, self.temperature).cpu())
            fingerprints = torch.stack(fingerprints)
            current_prediction = self._predict(interpreter, ids)
            expected = self.y[:, 3].cpu()
            report = {'update': update, 'probe_episodes': len(ids),
                      'states_per_symbol': len(states), 'symbols_used': int((uses > 0).sum()),
                      'distinct_programmes': len(torch.unique(ids, dim=0)),
                      'interpreter_probe_temperature': self.temperature,
                      'native_interpreter_temperature': original_config.temperature,
                      'hard_program_fixed_temperature_accuracy':
                          float(current_prediction.eq(expected).all(-1).float().mean()),
                      'comparison_update': None}
            save = {'codes': ids.numpy(), 'symbol_counts': uses.numpy(),
                    'modal_symbol_outputs': fingerprints.argmax(-1).numpy().astype('uint8'),
                    'current_predictions': current_prediction.numpy()}
            if self.previous is not None:
                old = self.previous
                distance = behavioural_distance(old['fingerprints'], fingerprints)
                mismatch = ids.ne(old['ids'])
                weights = (uses + old['uses']).float()
                weights /= weights.sum()
                non_skip_weights = weights.clone()
                non_skip_weights[interpreter.config.skip_id] = 0
                non_skip_weights /= non_skip_weights.sum().clamp_min(1e-30)
                report.update({'comparison_update': old['update'],
                    'behaviour_js_bits_non_skip_usage_weighted':
                        float((non_skip_weights * distance['js_bits']).sum()),
                    'slot_reassignment_fraction': float(mismatch.float().mean()),
                    'programme_reassignment_fraction': float(mismatch.any(-1).float().mean()),
                    'behaviour_js_bits_all_symbols': float(distance['js_bits'].mean()),
                    'behaviour_js_bits_usage_weighted': float((weights * distance['js_bits']).sum()),
                    'behaviour_position_change_usage_weighted':
                        float((weights * distance['position_change']).sum()),
                    'symbol_metrics': {key: value.tolist() for key, value in distance.items()}})
                old_d_new_g = self._predict(old['interpreter'], ids)
                new_d_old_g = self._predict(interpreter, old['ids'])
                predictions = {'old_G_old_D': old['prediction'], 'new_G_old_D': old_d_new_g,
                               'old_G_new_D': new_d_old_g, 'new_G_new_D': current_prediction}
                report['cross_checkpoint_accuracy'] = {
                    key: float(pred.eq(expected).all(-1).float().mean())
                    for key, pred in predictions.items()}
                changed = mismatch.any(-1)
                report['cross_checkpoint_accuracy_changed_programmes'] = {
                    key: (float(pred[changed].eq(expected[changed]).all(-1).float().mean())
                          if changed.any() else None)
                    for key, pred in predictions.items()}
                report['changed_programme_count'] = int(changed.sum())
                save.update({key: value.numpy() for key, value in predictions.items()})
                save.update({key: value.numpy() for key, value in distance.items()})
                save['previous_codes'] = old['ids'].numpy()
            np.savez_compressed(self.output / f'probe-{update:06d}.npz', **save)
            write_json(self.output / f'probe-{update:06d}.json', report)
            # In-memory previous model for the four pairings; not used in training.
            self.previous = {'update': update, 'ids': ids, 'uses': uses,
                             'fingerprints': fingerprints, 'prediction': current_prediction,
                             'interpreter': copy.deepcopy(interpreter)}
            return report
        finally:
            interpreter.config = original_config
            generator.train(modes[0])
            interpreter.train(modes[1])
