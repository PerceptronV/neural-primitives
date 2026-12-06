"""Unlabelled training-programme library search; selection sees support I/O only."""
from __future__ import annotations
import argparse,json,time,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from primitive_semantics_nli import Executor,ROOT,DATA,EXPECTED
from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import write_json,module_hash

LIB_SOURCE=ROOT/'runs/nli-vocabulary-diagnostic-20261201-v1/codes.npz'
SELECTION=ROOT/'runs/nli-best63k-gradient-search-20261117-v1/large/selection.json'

def library():
    # No evaluator sidecar or task labels are accessed here.
    codes=np.load(LIB_SOURCE)['calibration_codes']
    return sorted(set(tuple(int(t) for t in row if t) for row in codes))


def make_selection(output):
    historical=json.loads(SELECTION.read_text())
    oldlabels=np.load(DATA/'test_ood.evaluator.npy',mmap_mode='r')
    excluded=set(int(oldlabels[r['index']]) for r in historical if r['partition']=='test_ood')
    functions=json.loads((DATA/'functions.evaluator.json').read_text())
    available=[f['id'] for f in functions if f['minimum_depth']>=2 and f['id'] not in excluded]
    rng=np.random.default_rng(2026120305)
    chosen=rng.choice(available,200,replace=False).tolist()
    x=rng.integers(0,100,size=(200,6,20),dtype=np.int16)
    y=np.empty_like(x)
    for i,task in enumerate(chosen):
        perm,offset=json.loads(functions[task]['canonical_source']);y[i]=(x[i,:,perm].T+offset)%100
    np.savez_compressed(output/'independent-data.npz',x=x,y=y,task_ids=chosen)
    request={'historical_selection_sha256':checksum(SELECTION),'historical':historical,'independent_task_ids':chosen,
        'independent_seed':2026120305,'historical_function_ids_excluded':sorted(excluded),'library':library(),
        'library_source_sha256':checksum(LIB_SOURCE),'checkpoint_sha256':EXPECTED,
        'beam_width':32,'max_macro_depth':4,'token_caps':[4,8],
        'selection':'minimum support NLL across all scored candidates; query unseen until selection',
        'candidate_dictionary':'all unique skip-stripped training generator outputs; no task labels or accuracy filtering',
        'random_control':'same number of scored candidates as beam, matched macro depth and token cap; independent random phrases with replacement',
        'raw_control':'beam32 over all15 active non-skip symbols; cap4; count/runtime explicitly reported, not FLOP-matched',
        'replication':'one frozen trained model; independent200 function IDs disjoint from historical1000 OOD'}
    write_json(output/'request.json',request)
    return request


def transition(ex,states,codes,batch=768):
    result=torch.empty_like(states)
    chunk=max(1,batch//states.shape[1])
    for start in range(0,len(codes),chunk):
        cs=codes[start:start+chunk];n=len(cs);supports=states.shape[1]
        state=states[start:start+n].flatten(0,1).clone()
        for position in range(max(map(len,cs),default=0)):
            active=[i for i,c in enumerate(cs) if position<len(c) and c[position]!=0]
            if not active:continue
            ids=torch.tensor([i*supports+j for i in active for j in range(supports)],device=ex.device)
            tokens=torch.tensor([ex.reverse[cs[i][position]] for i in active for j in range(supports)],device=ex.device)
            h=ex.d.positions(state[ids]@ex.d.embedding)
            control=ex.d.control.embedding[tokens,None]
            for layer in ex.d.transition:h=layer(h,memory=control)
            state[ids]=(ex.d.readout(h)/ex.d.config.temperature).softmax(-1)
        result[start:start+n]=state.reshape(n,supports,20,101)
    return result


def nll(state,targets):
    ix=targets[None,:,:,None].expand(len(state),-1,-1,-1)
    return -state.gather(-1,ix).clamp_min(1e-9).log().mean((1,2,3))


def beam_search(ex,x,y,phrases,token_cap,depth=4,width=32):
    state=ex.state(x)[None];targets=torch.as_tensor(y+1,device=ex.device).long()
    beams=[()];paths=[()];seen={()};best=(float(nll(state,targets)[0]),(),())
    pool=[{'code':[],'path':[],'nll':best[0]}];counts=[];transitions=0
    for d in range(depth):
        candidates=[];candidatepaths=[];parents=[];suffix=[]
        for i,old in enumerate(beams):
            for j,p in enumerate(phrases):
                code=old+tuple(p)
                if not p or len(code)>token_cap or code in seen:continue
                seen.add(code);candidates.append(code);candidatepaths.append(paths[i]+(j,));parents.append(i);suffix.append(p)
        if not candidates:break
        states=transition(ex,state[parents],suffix);scores=nll(states,targets)
        transitions+=sum(len(c)*len(x) for c in suffix);counts.append(len(candidates))
        values=scores.cpu().numpy();win=int(values.argmin())
        if values[win]<best[0]:best=(float(values[win]),candidates[win],candidatepaths[win])
        pool.extend({'code':list(c),'path':list(p),'nll':float(v)} for c,p,v in zip(candidates,candidatepaths,values))
        keep=np.argsort(values,kind='stable')[:width];state=states[keep];beams=[candidates[i] for i in keep];paths=[candidatepaths[i] for i in keep]
    return {'support_nll':best[0],'code':list(best[1]),'path':list(best[2]),'candidate_counts':counts,'candidates':len(pool),'transition_examples':transitions},pool


def score_programmes(ex,x,y,codes):
    target=torch.as_tensor(y+1,device=ex.device).long();out=[]
    for start in range(0,len(codes),128):
        chunk=codes[start:start+128];states=ex.state(x)[None].expand(len(chunk),-1,-1,-1).clone()
        # Group full programmes. Random controls do not benefit from beam prefix caching.
        states=transition(ex,states,chunk);out.extend(nll(states,target).cpu().tolist())
    return np.array(out)


def random_search(ex,x,y,phrases,pool,token_cap,seed):
    rng=np.random.default_rng(seed);codes=[()];paths=[()]
    bylength={}
    for i,p in enumerate(phrases):bylength.setdefault(len(p),[]).append(i)
    for row in pool[1:]:
        # Match each candidate's exact phrase-length profile, hence depth and emitted-token budget.
        path=tuple(int(rng.choice(bylength[len(phrases[j])])) for j in row['path'])
        code=tuple(t for j in path for t in phrases[j]);assert len(code)<=token_cap
        paths.append(path);codes.append(code)
    values=score_programmes(ex,x,y,codes);win=int(values.argmin())
    return {'support_nll':float(values[win]),'code':list(codes[win]),'path':list(paths[win]),'candidates':len(codes),'unique_candidates':len(set(codes)),
            'transition_examples':sum(len(c)*len(x) for c in codes)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--prepare',action='store_true');ap.add_argument('--limit',type=int);ap.add_argument('--start',type=int,default=0);ap.add_argument('--controls',action='store_true');args=ap.parse_args()
    torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
    if args.prepare:
        args.output.mkdir(exist_ok=False,parents=True);make_selection(args.output);shutil.copy(__file__,args.output/'executed_source.py');return
    request=json.loads((args.output/'request.json').read_text());ex=Executor(args.device);phrases=[tuple(p) for p in request['library'] if p]
    records=request['historical']+[{'index':i,'partition':'independent','seed':2026120400+i} for i in range(200)]
    arrays={p:{k:np.load(DATA/f'{p}.{k}.npy',mmap_mode='r') for k in ['x','y']} for p in ['test_id','test_ood']}
    arrays['independent']=dict(np.load(args.output/'independent-data.npz'))
    out=args.output/f'records-{args.start:04d}.jsonl';assert not out.exists()
    stopped=args.start+args.limit if args.limit else len(records)
    for ordinal,row in list(enumerate(records))[args.start:stopped]:
        a=arrays[row['partition']];x=np.array(a['x'][row['index']]);y=np.array(a['y'][row['index']]);result={'ordinal':ordinal,**row,'methods':{}}
        for cap in [4,8]:
            tick=time.perf_counter();selected,pool=beam_search(ex,x[:3],y[:3],phrases,cap)
            selected['seconds']=time.perf_counter()-tick
            pred=ex.execute(x[3:],selected['code']);selected.update(correct=int(np.all(pred==y[3:],axis=-1).sum()),queries=3,prediction=pred.tolist())
            result['methods'][f'macro{cap}']=selected
            if args.controls:
                tick=time.perf_counter();random=random_search(ex,x[:3],y[:3],phrases,pool,cap,row['seed']+cap)
                random['seconds']=time.perf_counter()-tick;pred=ex.execute(x[3:],random['code']);random.update(correct=int(np.all(pred==y[3:],axis=-1).sum()),queries=3,prediction=pred.tolist())
                result['methods'][f'random{cap}']=random
            # Keep exact support-only candidate pool for state-policy replay/audit.
            write_json(args.output/f'pool-{ordinal:04d}-cap{cap}.json',pool)
        if args.controls:
            tick=time.perf_counter();raw,_=beam_search(ex,x[:3],y[:3],[(t,) for t in ex.original_ids if t],4)
            raw['seconds']=time.perf_counter()-tick;pred=ex.execute(x[3:],raw['code']);raw.update(correct=int(np.all(pred==y[3:],axis=-1).sum()),queries=3,prediction=pred.tolist());result['methods']['raw4']=raw
        result['weights_unchanged']=module_hash(ex.d)==ex.hash
        with out.open('a') as f:f.write(json.dumps(result)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='methods'}),{k:(v['correct'],round(v['seconds'],3),v['candidates']) for k,v in result['methods'].items()},flush=True)

if __name__=='__main__':main()
