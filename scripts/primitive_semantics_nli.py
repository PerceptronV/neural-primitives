"""Frozen NLI semantics, state interventions and composition; no training."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from experiments.nli_paper_control.model import make_pair, set_temperatures
from experiments.nli_paper_control.data import checksum
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.models.symbolic import SymbolicConfig

ROOT=Path(__file__).resolve().parents[1]
CKPT=ROOT/'runs/nli-vocabulary-diagnostic-20261201-v1/compact-4x16-hard-program.pt'
DATA=ROOT/'runs/nli-paper-control-20261103-v1/dataset'
EXPECTED='42e799750ca6d49829376c64ecb25bc808e6d8fb4719c96e0e14d133a0c26618'


class Executor:
    def __init__(self, device='cpu'):
        assert checksum(CKPT)==EXPECTED
        saved=torch.load(CKPT,map_location='cpu',weights_only=False)
        cfg=SymbolicConfig(**saved['model_config'])
        g,d=make_pair(cfg,saved['annealing'])
        g.load_state_dict(saved['producer']);d.load_state_dict(saved['consumer'])
        set_temperatures(g,d,saved['annealing'],saved['update'])
        self.d=d.to(device).eval();self.device=device
        self.original_ids=saved['original_symbol_ids'];self.reverse={v:i for i,v in enumerate(self.original_ids)}
        self.hash=module_hash(d)
        self.d.config=replace(d.config,program_length=64)
        self.initial=torch.nn.functional.one_hot
        self.dtype=d.embedding.dtype

    def state(self,x):
        return F.one_hot(torch.as_tensor(x,device=self.device,dtype=torch.long)+1,101).to(self.dtype)

    def step(self,state,original_token):
        if original_token==0:return state
        t=self.reverse[original_token]
        hidden=self.d.positions(state@self.d.embedding)
        control=self.d.control.embedding[t][None,None].expand(len(state),1,-1)
        for layer in self.d.transition:hidden=layer(hidden,memory=control)
        return (self.d.readout(hidden)/self.d.config.temperature).softmax(-1)

    def macro(self,state,code,hard_each=False):
        for token in code:
            state=self.step(state,int(token))
            if hard_each:state=self.harden(state)
        return state

    def harden(self,state):
        return F.one_hot(state.argmax(-1),101).to(self.dtype)

    def execute(self,x,code,hard_each=False,batch=128):
        result=[]
        for start in range(0,len(x),batch):
            state=self.macro(self.state(x[start:start+batch]),code,hard_each)
            result.append(state.argmax(-1).cpu().numpy().astype('int16')-1)
        return np.concatenate(result)

    def verify(self,x,code):
        state=self.macro(self.state(x),code)
        ids=torch.tensor([[self.reverse[t] for t in code]],device=self.device).expand(len(x),-1)
        if not len(code):ids=torch.zeros((len(x),1),device=self.device,dtype=torch.long)
        values=F.one_hot(ids,16).to(self.dtype)
        programme=Program(values,torch.ones(values.shape[:2],device=self.device,dtype=torch.bool),'relaxed')
        official=self.d(torch.as_tensor(x,device=self.device).long()+1,programme).exp()
        torch.testing.assert_close(state,official,atol=2e-7,rtol=2e-6)
        assert np.array_equal(state.argmax(-1).cpu().numpy(),official.argmax(-1).cpu().numpy())


def normal_form(x,y):
    score=np.zeros((100,20,20),dtype=np.int32)
    for j in range(20):
        valid=(y[:,j]>=0)&(y[:,j]<100)
        for i in range(20):
            score[:,j,i]=np.bincount((y[valid,j]-x[valid,i])%100,minlength=100)
    best=None
    for shift in range(100):
        rows,cols=linear_sum_assignment(-score[shift])
        correct=int(score[shift,rows,cols].sum())
        if best is None or correct>best[0]:best=(correct,shift,cols.tolist())
    return {'permutation':best[2],'offset':best[1],'calibration_token_accuracy':best[0]/x.size}


def apply_form(x,form):
    return (x[:,form['permutation']]+form['offset'])%100


def training_macros():
    prior=np.load(ROOT/'runs/nli-vocabulary-diagnostic-20261201-v1/codes.npz')
    labels=np.load(DATA/'train_fit.evaluator.npy',mmap_mode='r')[prior['calibration_indices']]
    functions=json.loads((DATA/'functions.evaluator.json').read_text())
    result={}
    for task in sorted(set(labels)):
        fs=functions[int(task)];assert len(fs['witness'])==1
        count=Counter(tuple(int(v) for v in row if v) for row in prior['calibration_codes'][labels==task])
        code,n=count.most_common(1)[0]
        perm,offset=json.loads(fs['canonical_source'])
        result[fs['witness'][0]]={'code':list(code),'count':n,'task_id':int(task),'permutation':perm,'offset':offset}
    return result


def probe_sets():
    rng=np.random.default_rng(2026120302)
    iid=rng.integers(0,100,size=(2048,20))
    binary=rng.choice([0,99],size=(512,20))
    constants=np.repeat(np.arange(100)[:,None],20,axis=1)
    ramps=(np.arange(20)[None]+np.arange(100)[:,None])%100
    perturb=[]
    for base in (0,37,99):
        for position in range(20):
            for value in range(0,100,5):
                row=np.full(20,base);row[position]=value;perturb.append(row)
    sorted_lists=np.sort(rng.integers(0,100,size=(512,20)),axis=1)
    return {'iid':iid,'binary':binary,'constants':constants,'ramps':ramps,
            'single_coordinate':np.array(perturb),'sorted':sorted_lists}


def score(pred,ref):
    return {'list_accuracy':float(np.all(pred==ref,axis=-1).mean()),
            'token_accuracy':float((pred==ref).mean()),'lists':len(pred)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cpu');args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ex=Executor(args.device);macros=training_macros();sets=probe_sets()
    calibration=np.random.default_rng(2026120301).integers(0,100,size=(256,20))
    ex.verify(calibration[:8],[433,84]);ex.verify(calibration[:8],[80,56]);ex.verify(calibration[:8],[])
    request={'checkpoint_sha256':EXPECTED,'script_sha256':checksum(__file__),'device':args.device,'temperature':ex.d.config.temperature,
             'macros':macros,'model_hash':ex.hash,'calibration_seed':2026120301,'test_seed':2026120302,'weights_updated':False}
    write_json(args.output/'request.json',request)
    np.savez_compressed(args.output/'probes.npz',calibration=calibration,**sets)
    results={'symbols':{},'macros':{},'composition':{},'state_intervention':{}}
    started=time.time()
    def save():
        results['elapsed_seconds']=time.time()-started;write_json(args.output/'summary.json',results)
    for name,code in [(str(t),[t]) for t in ex.original_ids]+[(k,v['code']) for k,v in macros.items()]:
        kind='symbols' if name.isdigit() else 'macros'
        outputs={'calibration':ex.execute(calibration,code)}
        form=normal_form(calibration,outputs['calibration'])
        rows={}
        for setname,x in sets.items():
            y=ex.execute(x,code);outputs[setname]=y
            rows[setname]={'normal_form':score(y,apply_form(x,form))}
            if kind=='macros':rows[setname]['task']=score(y,apply_form(x,macros[name]))
        results[kind][name]={'code':code,'normal_form':form,'scores':rows}
        np.savez_compressed(args.output/f'{kind}-{name}.npz',**outputs)
        print(kind,name,form,rows['iid'],flush=True);save()
    # Composition competence subset is selected only on fresh calibration inputs.
    eligible=[]
    for name,v in macros.items():
        a=np.load(args.output/f'macros-{name}.npz')['calibration']
        if score(a,apply_form(calibration,v))['list_accuracy']>=.95:eligible.append(name)
    x=np.random.default_rng(2026120303).integers(0,100,size=(128,20))
    np.save(args.output/'composition-inputs.npy',x)
    names=list(macros);output={mode:np.empty((len(names),len(names),len(x),20),dtype=np.int16) for mode in ('soft','boundary_hard','every_token_hard')}
    ref=np.empty_like(output['soft'])
    for ai,a in enumerate(names):
        first=ex.macro(ex.state(x),macros[a]['code'])
        firsthard=ex.macro(ex.state(x),macros[a]['code'],True)
        for bi,b in enumerate(names):
            ref[ai,bi]=apply_form(apply_form(x,macros[a]),macros[b])
            for mode,state,each in [('soft',first,False),('boundary_hard',ex.harden(first),False),('every_token_hard',firsthard,True)]:
                output[mode][ai,bi]=ex.macro(state,macros[b]['code'],each).argmax(-1).cpu().numpy()-1
        print('composition',a,flush=True)
    rows=[]
    for ai,a in enumerate(names):
        for bi,b in enumerate(names):
            rows.append({'first':a,'second':b,'eligible':a in eligible and b in eligible,
                         **{mode:score(y[ai,bi],ref[ai,bi])['list_accuracy'] for mode,y in output.items()}})
    results['composition']={'task_names':names,'eligible_calibration95':eligible,'rows':rows}
    np.savez_compressed(args.output/'composition-predictions.npz',target=ref,**output);save()
    # State causal interventions for the mode prefix, matched recipient/donor inputs.
    x=np.random.default_rng(2026120304).integers(0,100,size=(1024,20))
    suffixes=[84,56,179,475]
    all_states=[]
    for st in range(0,len(x),128):all_states.append(ex.step(ex.state(x[st:st+128]),433).cpu())
    prefix=torch.cat(all_states);modal=prefix.argmax(-1);mass=prefix.max(-1).values
    groups={}
    for i,key in enumerate(map(tuple,modal.numpy())):groups.setdefault(key,[]).append(i)
    donor=np.arange(len(x))
    for ids in groups.values():donor[ids]=np.roll(ids,1)
    valid=donor!=np.arange(len(x))
    probability_mass=mass.numpy()
    arrays={'input':x,'modal':modal.numpy()-1,'top_probability':probability_mass,'donor':donor,'donor_distinct':valid}
    details={}
    for suffix in suffixes:
        baseline=[];conditions={k:[] for k in ['hard','tail_donor','top2','top4','top8','top16','top32','top64']}
        for st in range(0,len(x),128):
            p=prefix[st:st+128].to(args.device);m=modal[st:st+128].to(args.device);q=prefix[donor[st:st+128]].to(args.device)
            b=ex.step(p,suffix).argmax(-1).cpu().numpy()-1;baseline.append(b)
            mask=F.one_hot(m,101).bool();pm=p.max(-1).values[...,None]
            tail=q.masked_fill(mask,0);tail=tail/tail.sum(-1,keepdim=True).clamp_min(1e-20)
            donor_state=torch.where(mask,pm,tail*(1-pm))
            variants={'hard':ex.harden(p),'tail_donor':donor_state}
            for k in (2,4,8,16,32,64):
                values,ix=p.topk(k,dim=-1);r=torch.zeros_like(p).scatter(-1,ix,values);variants[f'top{k}']=r/r.sum(-1,keepdim=True)
            for label,state in variants.items():conditions[label].append(ex.step(state,suffix).argmax(-1).cpu().numpy()-1)
        baseline=np.concatenate(baseline);arrays[f'{suffix}-baseline']=baseline
        row={'modal_patterns':len(groups),'donor_eligible':int(valid.sum()),'mean_top_probability':float(mass.mean()),'conditions':{}}
        for label,pieces in conditions.items():
            pred=np.concatenate(pieces);arrays[f'{suffix}-{label}']=pred
            row['conditions'][label]={'baseline_agreement':score(pred,baseline)['list_accuracy'],
                'donor_baseline_agreement':score(pred[valid],baseline[donor][valid])['list_accuracy'] if valid.any() else None}
        details[str(suffix)]=row
    results['state_intervention']=details
    np.savez_compressed(args.output/'state-interventions.npz',**arrays)
    assert module_hash(ex.d)==ex.hash
    results['weights_unchanged']=True;results['status']='complete';save()


if __name__=='__main__':main()
