"""Can the tagged increment symbol be described by a value lookup?"""
import json
from pathlib import Path

import numpy as np
import torch
from primitive_semantics_nli import Executor, ROOT
from language_regularisation.common.provenance import module_hash

@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    out = ROOT/'runs/seven-minute-token80-20261203-v1'
    out.mkdir(exist_ok=False)
    reader = Executor('cuda:0')
    eps = json.loads((ROOT/'runs/primitive-semantics-flag-20261203-v1/summary.json').read_text())['calibrated_epsilon']
    rng = np.random.default_rng(2026120371)
    calibration = rng.integers(100,size=(4096,20))
    test = rng.integers(100,size=(2048,20))
    donor = rng.integers(100,size=test.shape)
    positions = np.arange(len(test))%20
    rows = np.arange(len(test))
    donor[rows,positions] = test[rows,positions]
    arrays = dict(calibration=calibration,test=test,donor=donor,positions=positions)
    metrics = {}
    for name, mass in [('bare',0.),('tagged',eps)]:
        def predict(x):
            outputs = []
            for batch in np.array_split(x,len(x)//128):
                state = reader.state(batch)*(1-mass)
                state[:,:,4] += mass
                outputs.append(reader.step(state,80).argmax(-1).cpu().numpy()-1)
            return np.concatenate(outputs)
        fit, truth, other = map(predict,[calibration,test,donor])
        counts = np.zeros((20,100,101),dtype=int)
        np.add.at(counts,(np.broadcast_to(np.arange(20),calibration.shape),calibration,fit+1),1)
        assert counts.sum(2).min()>0
        lookups = {'increment':(test+1)%100,'value':counts.sum(0).argmax(-1)[test]-1,'position_value':counts.argmax(-1)[np.arange(20),test]-1}
        metrics[name] = {k:dict(exact_lists=int((v==truth).all(1).sum()),correct_positions=int((v==truth).sum())) for k,v in lookups.items()}
        changed = np.flatnonzero(truth[rows,positions]!=other[rows,positions])
        metrics[name]['changed_context_count'] = len(changed)
        if len(changed):
            i=int(changed[0]);j=int(positions[i])
            metrics[name]['first_witness']=dict(row=i,position=j,input=int(test[i,j]),original=int(truth[i,j]),replaced=int(other[i,j]))
        arrays.update({f'{name}_fit':fit,f'{name}_truth':truth,f'{name}_other':other})
    assert module_hash(reader.d)==reader.hash
    np.savez_compressed(out/'arrays.npz',**arrays)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(metrics)
if __name__=='__main__':
    main()
