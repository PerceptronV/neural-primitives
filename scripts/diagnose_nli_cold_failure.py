"""Frozen-checkpoint CPU diagnostics of the cold 4x16 NLI failure."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.model import make_pair, set_temperatures
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.models.symbolic import SymbolicConfig

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'runs/nli-4x16-gumbel-20261115-v4/training'
DATA = ROOT / 'runs/nli-paper-control-20261103-v1/dataset'


def load(step):
    path = TRAIN / ('best-id-diagnostic.pt' if step == 23000 else f'recovery-{step:06d}.pt')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    assert payload['update'] == step
    assert payload['data_manifest_sha256'] == checksum(DATA / 'manifest.json')
    return payload, path


def norm(values):
    return math.sqrt(sum(float(x.double().square().sum()) for x in values))


def weight_report(payload, previous):
    report = {'update': payload['update']}
    for part in ('producer', 'consumer'):
        weights = payload[part]
        report[part] = {'norm': norm(weights.values()), 'max_absolute_weight': max(float(x.abs().max()) for x in weights.values()),
                        'finite': all(bool(x.isfinite().all()) for x in weights.values())}
        if previous:
            report[part]['displacement_from_previous'] = norm([weights[k] - previous[part][k] for k in weights])
            report[part]['previous_update'] = previous['update']
        groups = {}
        for name, value in weights.items():
            groups.setdefault(name.split('.')[0], []).append(value)
        report[part]['groups'] = {name: norm(values) for name, values in groups.items()}
    if 'optimiser' in payload:
        p, c = make_pair(SymbolicConfig(**payload['model_config']), payload['config']['annealing'])
        lengths = [len(list(p.parameters())), len(list(c.parameters()))]
        opt = payload['optimiser']; group = opt['param_groups'][0]
        assert len(group['params']) == sum(lengths) and group['weight_decay'] == 0
        b1, b2 = group['betas']; updates = []
        for pid in group['params']:
            state = opt['state'][pid]; step = float(state['step'])
            m = state['exp_avg'].double() / (1 - b1 ** step)
            v = state['exp_avg_sq'].double() / (1 - b2 ** step)
            updates.append(group['lr'] * m / (v.sqrt() + group['eps']))
        report['reconstructed_last_adam_update_norm'] = {
            'producer': norm(updates[:lengths[0]]), 'consumer': norm(updates[lengths[0]:]), 'total': norm(updates)}
    return report


def pair(payload):
    p, c = make_pair(SymbolicConfig(**payload['model_config']), payload['config']['annealing'])
    p.load_state_dict(payload['producer']); c.load_state_dict(payload['consumer'])
    set_temperatures(p, c, payload['config']['annealing'], payload['update'])
    p.eval(); c.eval()
    assert module_hash(p) == payload['producer_hash'] and module_hash(c) == payload['consumer_hash']
    return p, c


@torch.no_grad()
def encode(producer, x, y, temp):
    producer.config = replace(producer.config, temperature=temp)
    return torch.cat([producer(x[i:i+128, :3], y[i:i+128, :3]).values for i in range(0, len(x), 128)])


@torch.no_grad()
def execute(consumer, values, x, y, labels, catalogue, temp, output):
    consumer.config = replace(consumer.config, temperature=temp)
    fields = {name: [] for name in ('predictions', 'correct', 'token_correct', 'nll', 'target_floor_fraction', 'target_tiny_fraction', 'output_entropy', 'max_probability', 'wrong_confidence_sum', 'wrong_count', 'logit_std')}
    for start in range(0, len(x), 128):
        qx = x[start:start+128, 3:]; qy = y[start:start+128, 3:]
        b, queries, length = qx.shape
        inp, target = qx.reshape(-1, length), qy.reshape(-1, length)
        v = values[start:start+b].repeat_interleave(queries, 0)
        program = Program(v, torch.ones(v.shape[:2], dtype=torch.bool), 'relaxed')
        captured = []
        handle = consumer.readout.register_forward_hook(lambda _m, _i, result, captured=captured: captured.append(result.detach()))
        try:
            logits = consumer(inp, program)
        finally:
            handle.remove()
        # Reconstruct only from actual readout tensors and assert agreement with the original forward.
        raw = F.one_hot(inp, consumer.config.observation_vocab).to(consumer.embedding)
        for slot, scores in enumerate(captured):
            skip = consumer.control.skip_probability(v[:, slot])[:, None, None]
            raw = skip * raw + (1 - skip) * (scores / temp).softmax(-1)
        torch.testing.assert_close(raw.clamp_min(1e-9).log(), logits, rtol=0, atol=0)
        lp = logits.log_softmax(-1); probs = lp.exp(); pred = lp.argmax(-1)
        correct = pred.eq(target); true_prob = raw.gather(-1, target[..., None]).squeeze(-1)
        confidence = probs.max(-1).values
        fields['predictions'].append(pred.reshape(b, queries, length).numpy().astype(np.uint8))
        fields['correct'].append(correct.all(-1).reshape(b, queries).numpy())
        def add(name, tensor, b=b, queries=queries):
            fields[name].append(tensor.reshape(b, queries, -1).mean(-1).numpy())
        add('token_correct', correct.float()); add('nll', -lp.gather(-1, target[..., None]).squeeze(-1))
        add('target_floor_fraction', (true_prob <= 1e-9).float()); add('target_tiny_fraction', (true_prob < 1e-6).float())
        add('output_entropy', -(probs * lp).sum(-1) / math.log(2)); add('max_probability', confidence)
        add('wrong_confidence_sum', confidence * ~correct); add('wrong_count', (~correct).float())
        # Raw readout spread before division by temperature, averaged across slots and positions.
        add('logit_std', torch.stack([s.std(-1) for s in captured]).mean(0))
    arrays = {name: np.concatenate(parts) for name, parts in fields.items()}
    arrays['program_values'] = values.numpy(); arrays['labels'] = labels
    np.savez_compressed(output, **arrays)
    report = {name: float(value.mean()) for name, value in arrays.items() if name not in {'predictions', 'program_values', 'labels'}}
    report['episodes'] = len(x); report['queries'] = arrays['correct'].size
    report['correct_count'] = int(arrays['correct'].sum()); report['wrong_confidence'] = report['wrong_confidence_sum'] / max(report['wrong_count'], 1e-30)
    report['program_confidence'] = float(values.max(-1).values.mean())
    report['program_entropy_bits'] = float(-(values * values.clamp_min(1e-38).log2()).sum(-1).mean())
    report['skip_mass_by_slot'] = values[:, :, 0].mean(0).tolist()
    report['argmax_distinct_codes'] = len(torch.unique(values.argmax(-1), dim=0))
    report['by_task'] = {}
    # Evaluator-only operation matching, after all model predictions have been fixed.
    preds = arrays['predictions'].astype(np.int16) - 1
    raw_x = x[:, 3:].numpy() - 1
    matches = []
    task_ids = sorted(np.unique(labels).tolist())
    for task in task_ids:
        permutation, increment = json.loads(catalogue[task]['canonical_source'])
        outputs = (raw_x[..., permutation] + increment) % 100
        matches.append(np.all(preds == outputs, -1))
    matches = np.stack(matches, -1)
    report['matches_any_known_primitive'] = float(matches.any(-1).mean())
    report['wrong_known_primitive'] = float((matches.any(-1) & ~arrays['correct']).mean())
    for task in task_ids:
        mask = labels == task
        report['by_task']['+'.join(catalogue[task]['witness'])] = {
            'episodes': int(mask.sum()), 'accuracy': float(arrays['correct'][mask].mean()),
            'nll': float(arrays['nll'][mask].mean()),
            'predicted_primitive_counts': {'+'.join(catalogue[other]['witness']): int(matches[mask, :, j].sum()) for j, other in enumerate(task_ids) if matches[mask, :, j].any()},
            'no_primitive_match': int((~matches[mask].any(-1)).sum())}
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / Path(__file__).name)
    torch.set_num_threads(4); torch.set_float32_matmul_precision('highest'); torch.manual_seed(20261116)
    started = time.time()
    manifest = json.loads((DATA / 'manifest.json').read_text())
    for name in ['val_id.x.npy', 'val_id.y.npy', 'val_id.evaluator.npy', 'functions.evaluator.json']:
        assert checksum(DATA / name) == manifest['checksums'][name]
    x = torch.from_numpy(np.load(DATA / 'val_id.x.npy').copy()).long() + 1
    y = torch.from_numpy(np.load(DATA / 'val_id.y.npy').copy()).long() + 1
    labels = np.load(DATA / 'val_id.evaluator.npy'); catalogue = json.loads((DATA / 'functions.evaluator.json').read_text())
    rng = np.random.default_rng(20261116)
    selected = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == t), 20, replace=False) for t in sorted(np.unique(labels))]))
    write_json(out / 'request.json', {'seed':20261116, 'threads':4, 'device':'cpu', 'started_unix':started,
        'training':str(TRAIN), 'data':str(DATA), 'manifest_sha256':checksum(DATA / 'manifest.json'),
        'subset_indices':selected.tolist(), 'subset_rule':'20 episodes per primitive; selection independent of checkpoint outputs; all three queries retained',
        'scope':'Full native-temperature validation for70/80/90/100k; fixed balanced subset for interventions and swaps; no training/search/test set'})
    progress = [json.loads(line) for line in (TRAIN / 'progress.jsonl').read_text().splitlines()]
    validation = json.loads((TRAIN / 'validation.json').read_text())
    write_json(out / 'recorded-validation.json', validation)
    write_json(out / 'recorded-progress.json', progress)
    gradient_stats = []
    for lo, hi in [(20000,30000),(70000,80000),(80000,90000),(90000,100000)]:
        records = [r for r in progress if lo < r['update'] <= hi]
        g = np.array([r['gradient_norm'] for r in records]); p = np.array([r['producer_gradient_norm'] for r in records]); c = np.sqrt(np.maximum(0, g*g-p*p))
        gradient_stats.append({'start_exclusive':lo,'end_inclusive':hi,'logged_updates':len(records),'clip_fraction':float((g>2).mean()),
            'median_clip_scale':float(np.median(np.minimum(1,2/g))), **{name:dict(zip(['median','p95','max'],np.percentile(v,[50,95,100]).tolist())) for name,v in [('global',g),('producer',p),('consumer_inferred',c)]}})
    write_json(out / 'gradients.json', gradient_stats)
    snapshots = {}; weights = []; previous = None; source_hashes = {}
    for step in [20000,23000,30000,40000,50000,60000,70000,80000,90000,100000]:
        payload, path = load(step)
        weights.append(weight_report(payload, previous)); previous = {'update':step,'producer':payload['producer'],'consumer':payload['consumer']}
        source_hashes[str(path)] = checksum(path)
        for name, expected in payload['source_hashes'].items():
            assert checksum(TRAIN / 'source' / name) == expected
            # New reporting scripts do not alter these bound scientific sources.
            assert checksum(ROOT / name) == expected
        if step in [23000,70000,80000,90000,100000]:
            snapshots[step] = {k:payload[k] for k in ['update','model_config','config','producer','consumer','producer_hash','consumer_hash']}
    write_json(out / 'weights.json', weights); write_json(out / 'checkpoint-hashes.json', source_hashes)
    pairs = {step:pair(payload) for step,payload in snapshots.items()}
    native = {}; conditions = {}; codes = {}; results = []
    for step, (producer, consumer) in pairs.items():
        ptemp = producer.config.temperature; ctemp = consumer.config.temperature
        codes[step] = {'native':encode(producer,x,y,ptemp), 'warm':encode(producer,x,y,.5)}
        if step != 23000:
            report, arrays = execute(consumer,codes[step]['native'],x,y,labels,catalogue,ctemp,out/f'native-{step}.npz')
            original = next(v for v in validation if v['update']==step)
            report['original_correct_count'] = original['correct']; report['cpu_original_correct_delta'] = report['correct_count'] - original['correct']
            report['original_nll'] = original['loss']; report['temperature_producer'] = ptemp; report['temperature_interpreter'] = ctemp
            if step == 100000:
                original_preds = np.load(TRAIN/'assessment/val_id-identity.npz')['predictions']
                report['original_prediction_token_mismatches'] = int((original_preds != arrays['predictions']).sum())
            native[step] = report
            write_json(out/'native.json',native)
            print(json.dumps({'phase':'native','step':step,'accuracy':report['correct'],'nll':report['nll'],'elapsed':time.time()-started}),flush=True)
        for name, code_kind, temp in [('native','native',ctemp),('producer_warm','warm',ctemp),('interpreter_warm','native',.5),('both_warm','warm',.5),('hard_native','native',ctemp)]:
            values = codes[step][code_kind][selected]
            if name == 'hard_native': values = F.one_hot(values.argmax(-1), values.shape[-1]).to(values)
            report,_ = execute(consumer,values,x[selected],y[selected],labels[selected],catalogue,temp,out/f'{step}-{name}.npz')
            conditions[f'{step}-{name}'] = report
        write_json(out/'temperature-interventions.json',conditions)
        print(json.dumps({'phase':'interventions','step':step,'elapsed':time.time()-started}),flush=True)
    for ps in pairs:
        for cs, (_, consumer) in pairs.items():
            if ps == cs:
                report = conditions[f'{ps}-both_warm']
            else:
                report,_ = execute(consumer,codes[ps]['warm'][selected],x[selected],y[selected],labels[selected],catalogue,.5,out/f'swap-{ps}-{cs}.npz')
            results.append({'producer_update':ps,'consumer_update':cs,'temperature_producer':.5,'temperature_interpreter':.5,'accuracy':report['correct'],'nll':report['nll'],'correct_count':report['correct_count'],'queries':report['queries']})
            write_json(out/'swaps.json',results)
        print(json.dumps({'phase':'swaps','producer':ps,'elapsed':time.time()-started}),flush=True)
    drift = []
    for a,b in zip([23000,70000,80000,90000],[70000,80000,90000,100000]):
        va,vb = codes[a]['warm'],codes[b]['warm']
        mid=(va+vb)/2
        js = .5*((va*(va.clamp_min(1e-38).log2()-mid.clamp_min(1e-38).log2())).sum(-1)+(vb*(vb.clamp_min(1e-38).log2()-mid.clamp_min(1e-38).log2())).sum(-1))
        drift.append({'from':a,'to':b,'temperature':.5,'slot_argmax_change_fraction':float((va.argmax(-1)!=vb.argmax(-1)).float().mean()),'program_argmax_change_fraction':float((va.argmax(-1)!=vb.argmax(-1)).any(-1).float().mean()),'mean_js_bits':float(js.mean())})
    write_json(out/'code-drift.json',drift)
    for step,(p,c) in pairs.items():
        assert module_hash(p)==snapshots[step]['producer_hash'] and module_hash(c)==snapshots[step]['consumer_hash']
    write_json(out/'status.json',{'status':'complete','seconds':time.time()-started,'frozen_weights_verified':True,'cpu_only':True,'subset_episodes':len(selected),'subset_queries':len(selected)*3})
    print(json.dumps({'complete':True,'seconds':time.time()-started}),flush=True)


if __name__ == '__main__':
    main()
