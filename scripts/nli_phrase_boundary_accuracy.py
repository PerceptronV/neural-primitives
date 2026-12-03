"""Evaluate frozen seed-0 compression phrasebooks on held-out list tasks."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.phrase_dictionary import PhraseDictionary
from language_regularisation.common.provenance import module_hash, write_json
from primitive_semantics_replication import FullExecutor


def active_cuts(phrases):
    """State projections that separate two active instructions; skips are identity."""
    length = sum(t != 0 for p in phrases for t in p)
    cuts = set()
    position = 0
    for phrase in phrases:
        position += sum(t != 0 for t in phrase)
        if 0 < position < length:
            cuts.add(position)
    return tuple(sorted(cuts))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    fit = json.loads((args.fit/'summary.json').read_text())
    checkpoint = Path(fit['checkpoint'])
    assert checksum(checkpoint) == fit['checkpoint_sha256']
    request = json.loads((checkpoint.parent/'request.json').read_text())
    data = Path(request['data'])
    assert checksum(data/'manifest.json') == request['data_manifest_sha256']
    manifest = json.loads((data/'manifest.json').read_text())
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    ex = FullExecutor(checkpoint, 'cuda:0')
    report = {'seed':0, 'update':ex.update, 'checkpoint_sha256':fit['checkpoint_sha256'],
              'source_sha256':checksum(__file__), 'fit_sha256':checksum(args.fit/'summary.json'),
              'temperatures':ex.temperatures, 'dictionary_sha256':{}, 'splits':{}}
    codecs = {}
    for variant, budgets in fit['conditions'].items():
        for budget, cell in budgets.items():
            path = args.fit/f'{variant}-{budget}.dictionary.json'
            codec = PhraseDictionary.loads(path.read_bytes())
            assert codec.phrases == tuple(map(tuple,cell['phrases']))
            name = f'{variant}-{budget}'
            codecs[name] = (variant, codec)
            report['dictionary_sha256'][name] = checksum(path)
    for split in ('val_id','test_id','test_ood'):
        corpus = root/'runs/nli-minimum-phrase-vocabulary-20261202-v1'/f'{split}.encoded.npz'
        assert checksum(corpus) == fit['corpus_sha256'][split]
        codes = np.load(corpus)['original_codes']
        prior = np.load(root/'runs/nli-vocabulary-diagnostic-20261201-v1'/f'compact-{split}.npz')
        indices = prior['ordered_episode_indices']
        assert np.array_equal(codes, prior['original_codes'])
        assert np.array_equal(indices, np.arange(len(codes)))
        arrays = []
        for key in ('x','y'):
            filename = f'{split}.{key}.npy'
            assert checksum(data/filename) == manifest['checksums'][filename]
            arrays.append(np.load(data/filename, mmap_mode='r')[indices,3:])
        inputs, targets = arrays
        targets = targets.astype(np.int16) + 1
        groups = defaultdict(list)
        for i, row in enumerate(codes.tolist()):
            groups[tuple(row)].append(i)
        conditions = ['relaxed','every_symbol',*codecs]
        predictions = {c:np.empty(targets.shape,dtype=np.uint8) for c in conditions}
        effective = {c:np.zeros(len(codes),dtype=bool) for c in conditions}
        for code, eps in groups.items():
            active = tuple(t for t in code if t)
            schedule = {'relaxed':(), 'every_symbol':tuple(range(1,len(active)))}
            for name, (variant,codec) in codecs.items():
                seq = code if variant=='four_slots' else active
                parsed = codec.encode(seq)
                assert parsed is not None and codec.decode(parsed) == seq
                schedule[name] = active_cuts([codec.phrases[i] for i in parsed])
            xx = inputs[eps].reshape(-1,inputs.shape[-1])
            for cuts in sorted(set(schedule.values())):
                outputs = []
                for start in range(0,len(xx),128):
                    state = ex.state(xx[start:start+128])
                    for i,t in enumerate(active,1):
                        state = ex.step(state,t)
                        if i in cuts:
                            state = ex.harden(state)
                    outputs.append(state.argmax(-1).cpu().numpy().astype(np.uint8))
                result = np.concatenate(outputs).reshape(len(eps),*targets.shape[1:])
                for name,positions in schedule.items():
                    if positions == cuts:
                        predictions[name][eps] = result
                        effective[name][eps] = bool(cuts)
        assert np.array_equal(predictions['relaxed'],prior['original_predictions'])
        correct = {c:(p==targets).all(-1) for c,p in predictions.items()}
        assert np.array_equal(correct['relaxed'],prior['original_correct'].reshape(targets.shape[:2]))
        report['splits'][split] = {
            c:{'correct':int(flags.sum()),'queries':flags.size,
               'queries_with_internal_active_cut':int(effective[c].sum()*targets.shape[1]),
               'lost_vs_relaxed':int((correct['relaxed'] & ~flags).sum()),
               'gained_vs_relaxed':int((~correct['relaxed'] & flags).sum())}
            for c,flags in correct.items()}
        np.savez_compressed(args.out/f'{split}.npz',targets=targets,codes=codes,**predictions)
        print(split, {c:r['correct'] for c,r in report['splits'][split].items()},flush=True)
    assert module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash
    write_json(args.out/'summary.json',report)


if __name__ == '__main__':
    main()
