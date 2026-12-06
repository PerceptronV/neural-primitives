"""Unlabelled finite-continuation boundary discovery with a strict six-minute cap."""
import json
import shutil
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from primitive_semantics_replication import FullExecutor
from primitive_semantics_nli import ROOT
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import write_json, module_hash
from experiments.nli_paper_control.data import checksum

OUT = ROOT / 'runs/primitive-semantics-boundary-discovery-20261203-v1'
OUT.mkdir(exist_ok=False)
SOURCES = {'seed0': ROOT/'runs/primitive-semantics-replication-methodcheck-20261203-v2',
           'seed1': ROOT/'runs/primitive-semantics-seed1-semantics-20261203-v2'}
models = {}
for name, source in SOURCES.items():
    request = json.loads((source/'request.json').read_text())
    programmes = sorted({tuple(p) for p in request['unlabelled_library'] if p}, key=lambda p:(len(p),p))
    candidates = sorted({p[i:j] for p in programmes for i in range(len(p)) for j in range(i+1,len(p)+1)}, key=lambda p:(len(p),p))
    continuations = sorted(set(programmes)|{(t,) for t in request['active_symbols'] if t}, key=lambda p:(len(p),p))
    models[name] = {'checkpoint':request['checkpoint'],'checkpoint_sha256':request['checkpoint_sha256'],
                    'source_request_sha256':checksum(source/'request.json'),
                    'programmes':programmes,'candidates':candidates,'continuations':continuations}
write_json(OUT/'request.json',{'seed':2026120322,'models':models,'calibration_inputs':256,'heldout_inputs':1024,
                             'safe_rule':'Mean exact-list continuation agreement >=99%, equally weighting every fixed continuation/input pair. No threshold tuning.',
                             'dictionary':'Safe phrases with no split into two shorter safe phrases. DP minimises number of dictionary phrases, lexicographic tie-break. Empty code maps to no phrases.',
                             'runtime_cap_seconds':360,'timing_gate':'First8 calibration candidates; weighted token-step projection plus25% overhead must fit remaining total360seconds.',
                             'scope':'Finite IID aggregate closure and segmentation fidelity; no operation labels, minimal-vocabulary or universal-grammar claim.',
                             'source_sha256':checksum(__file__),'executor_source_sha256':checksum(Path(__file__).with_name('primitive_semantics_replication.py'))})
shutil.copy(__file__,OUT/'executed_source.py')
shutil.copy(Path(__file__).with_name('primitive_semantics_replication.py'),OUT/'executor_source.py')
rng=np.random.default_rng(2026120322)
inputs={'calibration':rng.integers(0,100,(256,20)), 'heldout':rng.integers(0,100,(1024,20))}
np.savez_compressed(OUT/'inputs.npz',**inputs)
torch.set_num_threads(2);torch.set_grad_enabled(False)
start=time.perf_counter();results={};preflight_done=False;processed_work=0
work_total=sum((256+1024)*sum(len(c)+2*sum(map(len,m['continuations'])) for c in m['candidates'])
               +4*1024*sum(map(len,m['programmes'])) for m in models.values())


def check_time():
    if time.perf_counter()-start>360:
        raise TimeoutError('Declared six-minute runtime cap reached; partial results retained.')


def segment(code,dictionary):
    best={len(code):()}
    for i in reversed(range(len(code))):
        choices=[(phrase,)+best[i+len(phrase)] for phrase in dictionary
                 if tuple(code[i:i+len(phrase)])==phrase and i+len(phrase) in best]
        if choices:best[i]=min(choices,key=lambda p:(len(p),p))
    return best.get(0)


def official(ex,x,code):
    ids=torch.tensor([code or [0]],device=ex.device).expand(len(x),-1)
    values=F.one_hot(ids,len(ex.original_ids)).float()
    p=Program(values,torch.ones(values.shape[:2],device=ex.device,dtype=torch.bool),'relaxed')
    return ex.d(torch.as_tensor(x,device=ex.device).long()+1,p).argmax(-1).cpu().numpy()-1


try:
    for name,meta in models.items():
        directory=OUT/name;directory.mkdir()
        ex=FullExecutor(Path(meta['checkpoint']),'cuda:0')
        records={};safe=set();results[name]={'phases':records}
        for phase,x in inputs.items():
            records[phase]=[]
            for index,code in enumerate(meta['candidates']):
                native_parts=[[] for _ in meta['continuations']];hard_parts=[[] for _ in meta['continuations']]
                for offset in range(0,len(x),128):
                    check_time();part=x[offset:offset+128];state=ex.macro(ex.state(part),code)
                    paired=torch.cat([state,ex.harden(state)])
                    for j,continuation in enumerate(meta['continuations']):
                        pred=ex.macro(paired,continuation).argmax(-1).cpu().numpy()-1
                        native_parts[j].append(pred[:len(part)]);hard_parts[j].append(pred[len(part):])
                native=np.stack([np.concatenate(v) for v in native_parts]);hard=np.stack([np.concatenate(v) for v in hard_parts])
                exact=np.all(native==hard,-1);agreements=exact.sum(-1)
                row={'code':code,'agreement_count':int(exact.sum()),'comparisons':exact.size,
                     'mean_exact_agreement':float(exact.mean()),'worst_continuation_exact_agreement':float(exact.mean(-1).min()),
                     'token_agreement':float((native==hard).mean()),'continuation_agreement_counts':agreements.tolist()}
                if phase=='calibration':
                    row['safe']=int(exact.sum())*100 >= exact.size*99
                    if row['safe']:safe.add(tuple(code))
                else:row['calibration_safe']=tuple(code) in safe
                records[phase].append(row)
                np.savez_compressed(directory/f'{phase}-{index:03d}.npz',native=native,hard=hard)
                write_json(directory/f'{phase}.json',records[phase])
                processed_work+=len(x)*(len(code)+2*sum(map(len,meta['continuations'])))
                if not preflight_done and phase=='calibration' and index==7:
                    elapsed=time.perf_counter()-start;projected=elapsed*work_total/processed_work*1.25
                    write_json(OUT/'preflight.json',{'elapsed_seconds':elapsed,'processed_weighted_steps':processed_work,
                                                  'total_weighted_steps':work_total,'projected_total_seconds_with25pct_margin':projected,
                                                  'passes':projected<=360})
                    preflight_done=True
                    if projected>360:raise TimeoutError('First8 timing projection exceeds declared six-minute cap; no full run.')
            if phase=='calibration':
                write_json(directory/'frozen-safe-phrases.json',{'safe':sorted(safe,key=lambda p:(len(p),p)),
                                                                'unsafe_complete_codes':[p for p in meta['programmes'] if tuple(p) not in safe]})
        dictionary=sorted([p for p in safe if not any(p[:i] in safe and p[i:] in safe for i in range(1,len(p)))],key=lambda p:(len(p),p))
        segmentation=[];saved={};x=inputs['heldout'];official_checks=0
        for index,code in enumerate([()]+[tuple(p) for p in meta['programmes']]):
            phrases=segment(code,dictionary)
            row={'code':code,'phrases':phrases,'covered':phrases is not None,'complete_code_calibration_safe':not code or code in safe}
            if phrases is None:
                segmentation.append(row);continue
            native_parts=[];segmented_parts=[]
            for offset in range(0,len(x),128):
                check_time();part=x[offset:offset+128]
                native=ex.macro(ex.state(part),code).argmax(-1).cpu().numpy()-1
                state=ex.state(part)
                for phrase in phrases:state=ex.harden(ex.macro(state,phrase))
                segmented=state.argmax(-1).cpu().numpy()-1
                np.testing.assert_array_equal(native,official(ex,part,list(code)))
                check=part.copy()
                for phrase in phrases:check=official(ex,check,list(phrase))
                np.testing.assert_array_equal(segmented,check)
                official_checks+=len(part)
                native_parts.append(native);segmented_parts.append(segmented)
            native=np.concatenate(native_parts);segmented=np.concatenate(segmented_parts)
            saved[f'{index:03d}_native']=native;saved[f'{index:03d}_segmented']=segmented
            row.update(agreement_count=int(np.all(native==segmented,-1).sum()),inputs=len(x),
                       exact_agreement=float(np.all(native==segmented,-1).mean()),token_agreement=float((native==segmented).mean()))
            segmentation.append(row)
        np.savez_compressed(directory/'segmentation-predictions.npz',**saved)
        training=np.load(SOURCES[name]/'training-codes.npz')['codes']
        frequencies=Counter(tuple(int(t) for t in row if t) for row in training)
        covered=sum(n for p,n in frequencies.items() if segment(p,dictionary) is not None)
        result={'dictionary':dictionary,'dictionary_size':len(dictionary),'candidate_count':len(meta['candidates']),
                'safe_count':len(safe),'training_programmes':len(meta['programmes'])+1,'training_episodes':len(training),
                'covered_training_episodes':covered,'training_frequencies':[{'code':p,'count':n} for p,n in frequencies.items()],
                'segmentation':segmentation,'official_query_checks':official_checks,
                'weights_unchanged':module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash}
        results[name].update(result);write_json(directory/'summary.json',result)
        del ex
    write_json(OUT/'summary.json',{'status':'complete','elapsed_seconds':time.perf_counter()-start,'models':results})
except TimeoutError as error:
    write_json(OUT/'summary.json',{'status':'censored','reason':str(error),'elapsed_seconds':time.perf_counter()-start,'models':results})
    print(str(error),flush=True)
else:
    print(json.dumps({'status':'complete','elapsed_seconds':time.perf_counter()-start,
                      'models':{k:{q:v[q] for q in ['dictionary_size','safe_count','covered_training_episodes']} for k,v in results.items()}}),flush=True)
