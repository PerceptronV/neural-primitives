"""Frozen-source, fixed-code output sharpness and hard-state sensitivity diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(Path(p).read_text())


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,v):
    Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def worker(args):
    import torch
    from torch.nn import functional as F

    import experiments.nli_paper_control.model as models
    from language_regularisation.common.interfaces import Program
    from language_regularisation.common.provenance import module_hash
    from language_regularisation.models.symbolic import SymbolicConfig

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision('highest')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    plan=read(args.base/'plan.json')
    run=next(r for r in plan['runs'] if r['id']==args.run_id)
    folder=Path(run['folder'])
    assert Path(models.__file__).resolve().is_relative_to(folder/'source')
    assert digest(folder/'request.json')==run['request_sha256']
    request=read(folder/'request.json')
    for name,sha in request['source_hashes'].items():
        assert digest(folder/'source'/name)==sha
    config=SymbolicConfig(**run['config']['model'])
    torch.manual_seed(run['config']['seed'])
    _,d=models.make_pair(config,run['config']['annealing'])
    d.eval()
    assert d.config.categorical_state=='soft'
    bank=np.load(args.base/f'bank-{run["group"]}.npz')
    audit=read(args.base/args.run_id/'evaluation.json')
    assert digest(args.base/f'bank-{run["group"]}.npz')==audit['bank_sha256']
    assert digest(args.base/args.run_id/'outputs.npz')==audit['outputs_sha256']
    old=np.load(args.base/args.run_id/'outputs.npz')
    points=[p for p in run['checkpoints'] if p['step']>=70000]
    queries=torch.tensor(bank['inputs']).long()
    ids=torch.tensor(bank['codes']).long()
    dest=args.output/args.run_id
    dest.mkdir()
    allrows=[]
    saved={}
    conditions=[('soft_T1',1.,False),('soft_T05',.5,False),('hard_states',1.,True)]
    for name,temp,hard in conditions:
        perstep=[]
        previous=None
        for point in points:
            step=point['step']
            assert digest(point['path'])==audit['checkpoint_sha256'][str(step)]
            state=torch.load(point['path'],map_location='cpu',weights_only=False)
            d.load_state_dict(state['consumer'])
            assert module_hash(d)==state['consumer_hash']
            d.config=replace(d.config,temperature=temp)
            out=[]
            intermediate=[]
            for start in range(0,len(ids),128):
                q=queries[start:start+128]
                v=F.one_hot(ids[start:start+128],config.alphabet_size).float()
                program=Program(v,torch.ones(v.shape[:2],dtype=torch.bool),config.channel)
                current=F.one_hot(q,config.observation_vocab).to(d.embedding)
                if not hard:
                    # Hook the actual frozen-source forward; reconstruct post-skip states exactly.
                    logits=[]
                    hook=d.readout.register_forward_hook(lambda m,a,o,logits=logits: logits.append(o))
                    output=d(q,program)
                    hook.remove()
                    assert len(logits)==config.program_length
                    for k,raw in enumerate(logits):
                        candidate=(raw/temp).softmax(-1)
                        skip=d.control.skip_probability(v[:,k])[:,None,None]
                        current=skip*current+(1-skip)*candidate
                        if k+1<config.program_length:
                            intermediate.append((current.max(-1).values.numpy(),
                                                 (ids[start:start+128,k]!=config.skip_id).numpy()))
                    assert torch.equal(current.clamp_min(1e-9).log(),output)
                else:
                    # Validation-only argmax AFTER every full transition, including skip mixing.
                    for k in range(config.program_length):
                        hidden=d.positions(current@d.embedding)
                        control=d.control(v[:,k])[:,None,:]
                        for layer in d.transition:
                            hidden=layer(hidden,memory=control)
                        candidate=(d.readout(hidden)/temp).softmax(-1)
                        skip=d.control.skip_probability(v[:,k])[:,None,None]
                        current=skip*current+(1-skip)*candidate
                        current=F.one_hot(current.argmax(-1),config.observation_vocab).to(current)
                out.append(current.numpy())
            p=np.concatenate(out)
            assert np.isfinite(p).all() and np.allclose(p.sum(-1),1,atol=1e-6)
            pred=p.argmax(-1).astype('uint8')
            oldi=int(np.flatnonzero(old['steps']==step)[0])
            if name=='soft_T1':
                assert np.array_equal(pred,old['predictions'][oldi])
            top=np.sort(p,axis=-1)[...,-2:]
            confidence=top[...,-1]
            margin=top[...,-1]-top[...,-2]
            entropy=-(p*np.log2(np.maximum(p,1e-30))).sum(-1)
            native=old['native_bank_indices'][oldi]
            strata={'shared_bank':np.arange(len(ids)), 'non_skip_bank':np.flatnonzero((bank['codes']!=0).any(-1)),
                    'native_programmes':native}
            rec={'step':step,'condition':name,'temperature':temp,'strata':{}}
            for stratum,indices in strata.items():
                c,m,h=confidence[indices],margin[indices],entropy[indices]
                rec['strata'][stratum]={'positions':int(c.size),'mean_max_p':float(c.mean()),
                    'median_max_p':float(np.median(c)),'fraction_max_p_ge_09':float((c>=.9).mean()),
                    'fraction_max_p_ge_099':float((c>=.99).mean()),'mean_entropy_bits':float(h.mean()),
                    'mean_margin':float(m.mean()),'fraction_margin_lt_01':float((m<.1).mean())}
            if intermediate:
                c=np.concatenate([x[0][x[1]].reshape(-1) for x in intermediate])
                rec['intermediate_non_skip_positions']={'positions':len(c),'mean_max_p':float(c.mean()),
                                                       'fraction_max_p_ge_09':float((c>=.9).mean())}
            if previous is not None:
                pp,prevconf,prevpred=previous
                changed=pred!=prevpred
                bothconf=(confidence>=.9)&(prevconf>=.9)
                mixture=(p+pp)/2
                js=(.5*(p*(np.log2(np.maximum(p,1e-30))-np.log2(np.maximum(mixture,1e-30))))+
                    .5*(pp*(np.log2(np.maximum(pp,1e-30))-np.log2(np.maximum(mixture,1e-30))))).sum(-1)
                rec['adjacent']={'whole_list_agreement':float((~changed).all(-1).mean()),
                    'position_agreement':float((~changed).mean()),'mean_JS_bits':float(js.mean()),
                    'changed_positions':int(changed.sum()),
                    'fraction_changes_confident_at_both':float(bothconf[changed].mean()) if changed.any() else None,
                    'mean_new_confidence_changed':float(confidence[changed].mean()) if changed.any() else None,
                    'mean_old_confidence_changed':float(prevconf[changed].mean()) if changed.any() else None}
                saved[f'{name}_{step}_js']=js
            previous=(p,confidence,pred)
            perstep.append(pred)
            saved[f'{name}_{step}_confidence']=confidence
            saved[f'{name}_{step}_margin']=margin
            saved[f'{name}_{step}_entropy']=entropy
            allrows.append(rec)
            print(json.dumps({'run':args.run_id, 'condition':name,'step':step}),flush=True)
            assert module_hash(d)==state['consumer_hash']
        saved[f'{name}_predictions']=np.stack(perstep)
    saved['steps']=np.array([p['step'] for p in points])
    np.savez_compressed(dest/'positions.npz',**saved)
    write(dest/'summary.json',{'run':args.run_id,'rows':allrows,'source_model_sha256':digest(models.__file__),
                             'checkpoint_sha256':{str(p['step']):audit['checkpoint_sha256'][str(p['step'])] for p in points},
                             'bank_sha256':audit['bank_sha256'],'positions_sha256':digest(dest/'positions.npz'),
                             'fixed_T1_predictions_match_prior':True,'trace_matches_forward_exactly':True,
                             'weights_unchanged':True})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run-id')
    args=parser.parse_args()
    args.base=args.base.resolve()
    args.output=args.output.resolve()
    if args.run_id:
        worker(args)
        return
    args.output.mkdir(exist_ok=False)
    script=Path(__file__).resolve()
    (args.output/'analysis-source.py').write_bytes(script.read_bytes())
    plan=read(args.base/'plan.json')
    runs=[r for r in plan['runs'] if r['id'] in ['fresh512_warm','fresh512_coldG','fresh16_warm',
                                               'fresh16_cold','cont_G','cont_D','cont_GD']]
    write(args.output/'request.json',{'base':str(args.base),'plan_sha256':digest(args.base/'plan.json'),
          'run_ids':[r['id'] for r in runs],'steps':[70000,80000,90000,100000],
          'conditions':['soft_T1','soft_T05','hard_states_T1'],'script_sha256':digest(script),
          'device':'cpu','query_labels_used':False})
    def launch(run):
        folder=Path(run['folder'])
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
                 MKL_NUM_THREADS='4',PYTHONPATH=f'{folder/"source"}:{folder/"source/src"}')
        with (args.output/f'{run["id"]}.log').open('w') as log:
            subprocess.run([sys.executable,str(script),'--base',str(args.base),'--output',str(args.output),
                            '--run-id',run['id']],check=True,cwd=folder/'source',env=env,stdout=log,stderr=subprocess.STDOUT)
        print(json.dumps({'complete':run['id']}),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(launch,runs))
    write(args.output/'status.json',{'status':'complete','runs':7})


if __name__=='__main__':
    main()
