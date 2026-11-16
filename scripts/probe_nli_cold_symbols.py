"""Follow-up temperature and single-symbol probes, retaining all outcomes."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diagnose_nli_cold_failure import DATA, encode, execute, load, pair

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--name', default='followup')
    args = parser.parse_args(); parent = args.parent.resolve(); out = parent/args.name; out.mkdir(exist_ok=False)
    shutil.copyfile(__file__,out/Path(__file__).name)
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    indices=np.array(json.loads((parent/'request.json').read_text())['subset_indices'])
    x=torch.from_numpy(np.load(DATA/'val_id.x.npy').copy()).long()+1
    y=torch.from_numpy(np.load(DATA/'val_id.y.npy').copy()).long()+1
    labels=np.load(DATA/'val_id.evaluator.npy'); cat=json.loads((DATA/'functions.evaluator.json').read_text())
    peak,_=load(23000); peak_p,peak_c=pair(peak); hot=(peak_p.config.temperature,peak_c.config.temperature)
    grid=[]; symbols=[]; code_summaries=[]
    with torch.no_grad():
        for step in [70000,80000,90000,100000]:
            payload,_=load(step); producer,consumer=pair(payload)
            native_c=consumer.config.temperature
            # 100k: complete 5x4 grid. Others: two explicitly declared reference settings.
            temps=[(p,c) for p in [.1,.3,.5,1.,hot[0]] for c in [.1,.3,.5,hot[1]]] if step==100000 else [(1.,1.),hot]
            cache={}
            for pt,ct in temps:
                if pt not in cache: cache[pt]=encode(producer,x[indices],y[indices],pt)
                report,_=execute(consumer,cache[pt],x[indices],y[indices],labels[indices],cat,ct,out/f'temp-{step}-{pt:.6f}-{ct:.6f}.npz')
                grid.append({'step':step,'producer_temperature':pt,'interpreter_temperature':ct,'accuracy':report['correct'],'nll':report['nll'],'token_accuracy':report['token_correct']})
                write_json(out/'temperature-grid.json',grid)
            consumer.config=__import__('dataclasses').replace(consumer.config,temperature=native_c)
            inputs=x[:256,3]
            known={'identity':inputs}
            for task in np.unique(labels):
                perm,inc=json.loads(cat[int(task)]['canonical_source'])
                known['+'.join(cat[int(task)]['witness'])]=((inputs-1)[:,perm]+inc)%100+1
            for condition, interpreter_temp in [('native',native_c),('fixed_0.5',.5)]:
                consumer.config=__import__('dataclasses').replace(consumer.config,temperature=interpreter_temp)
                predictions=[]
                for token in range(16):
                    ids=torch.zeros(len(inputs),4,dtype=torch.long);ids[:,0]=token
                    values=F.one_hot(ids,16).float()
                    program=Program(values,torch.ones(ids.shape,dtype=torch.bool),'relaxed')
                    pred=consumer(inputs,program).argmax(-1);predictions.append(pred.numpy().astype(np.uint8))
                    scores={name:{'exact':float(pred.eq(target).all(-1).float().mean()),'token':float(pred.eq(target).float().mean())} for name,target in known.items()}
                    best=max(scores,key=lambda name:scores[name]['token'])
                    symbols.append({'step':step,'token':token,'condition':condition,'interpreter_temperature':interpreter_temp,'best_token_match':best,'scores':scores})
                np.savez_compressed(out/f'single-symbol-{step}-{condition}.npz',predictions=np.stack(predictions),input=inputs.numpy())
                write_json(out/'single-symbols.json',symbols)
            arrays=np.load(parent/f'native-{step}.npz');v=arrays['program_values'];codes=v.argmax(-1)
            for task in np.unique(labels):
                selected=labels==task;distinct,counts=np.unique(codes[selected],axis=0,return_counts=True);j=counts.argmax()
                code_summaries.append({'step':step,'task':'+'.join(cat[int(task)]['witness']),'modal_code':distinct[j].tolist(),'modal_fraction':float(counts[j]/selected.sum()),'mean_probabilities':v[selected].mean(0).tolist(),'accuracy':float(arrays['correct'][selected].mean()),'token_accuracy':float(arrays['token_correct'][selected].mean())})
            write_json(out/'task-codes.json',code_summaries)
            assert module_hash(producer)==payload['producer_hash'] and module_hash(consumer)==payload['consumer_hash']
            print(json.dumps({'step':step,'done':True}),flush=True)
    write_json(out/'status.json',{'status':'complete','peak_reference_temperatures':hot,'frozen_weights_verified':True,'single_symbol_inputs':256,'single_symbol_program':'[symbol,0,0,0]; one-hot; no Gumbel; native and fixed0.5 interpreter temperatures','temperature_grid_queries_per_condition':len(indices)*3})


if __name__=='__main__':
    main()
