"""Score seed-0 phrase cuts on all supplied pairs of separately inferred operations."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.phrase_dictionary import PhraseDictionary
from language_regularisation.common.provenance import module_hash, write_json
from nli_phrase_boundary_accuracy import active_cuts
from primitive_semantics_nli import apply_form
from primitive_semantics_replication import FullExecutor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank', type=Path)
    parser.add_argument('dictionary', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((args.bank/'request.json').read_text())
    checkpoint = Path(metadata['checkpoint'])
    assert checksum(checkpoint) == metadata['checkpoint_sha256']
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    ex = FullExecutor(checkpoint,'cuda:0')
    codec = PhraseDictionary.loads(args.dictionary.read_bytes())
    macros = metadata['task_macros_for_annotation_only']
    total = dict.fromkeys(('soft','every_token_hard','boundary_hard','learned'),0)
    labels, outputs, targets = [], {k:[] for k in total}, []
    with np.load(args.bank/'predictions.npz') as prior:
        x = prior['composition_input']
        assert x.shape == (128,20) and len(macros) == 23
        for a,b in product(sorted(macros),repeat=2):
            left,right = macros[a],macros[b]
            code = left['code']+right['code']
            assert 0 not in code
            ids = codec.encode(code)
            assert ids is not None and tuple(code) == codec.decode(ids)
            cuts = active_cuts([codec.phrases[i] for i in ids])
            state = ex.state(x)
            for i,token in enumerate(code,1):
                state = ex.step(state,token)
                if i in cuts:
                    state = ex.harden(state)
            target = apply_form(apply_form(x,left),right)
            targets.append(target)
            labels.append((a,b))
            for mode in total:
                pred = (state.argmax(-1).cpu().numpy()-1 if mode=='learned'
                        else prior[f'composition_{a}_{b}_{mode}'])
                outputs[mode].append(pred)
                total[mode] += int((pred==target).all(-1).sum())
            # Cross-check every learned result that uses an existing control's cuts.
            for mode,control_cuts in [('soft',()),('every_token_hard',tuple(range(1,len(code)))),
                                      ('boundary_hard',active_cuts([left['code'],right['code']]))]:
                if cuts == control_cuts:
                    np.testing.assert_array_equal(outputs['learned'][-1],outputs[mode][-1])
    assert module_hash(ex.d) == ex.hash
    np.savez_compressed(args.out/'pairs.npz',pairs=labels,targets=np.asarray(targets,dtype=np.int16),
                        **{k:np.asarray(v,dtype=np.int16) for k,v in outputs.items()})
    report = {'pairs':len(labels),'queries':len(labels)*len(x),'correct':total,
              'dictionary_sha256':checksum(args.dictionary),'source_sha256':checksum(__file__),
              'bank_sha256':checksum(args.bank/'predictions.npz'),'checkpoint_sha256':checksum(checkpoint)}
    write_json(args.out/'summary.json',report)
    print(report)


if __name__=='__main__':
    main()
