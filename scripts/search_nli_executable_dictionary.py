"""Training-only semantic rewrite search and joint executable-vocabulary selection."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from torch.nn import functional as F

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.model import make_pair, set_temperatures
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash
from language_regularisation.models.symbolic import SymbolicConfig

GPU='GPU-56feab46-0cb2-c004-f96d-cbf569729df0'


def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-depth',type=int,default=4)
    args=parser.parse_args()
    root,out=args.root.resolve(),args.output.resolve()
    assert 1<=args.max_depth<=4
    assert os.environ['CUDA_VISIBLE_DEVICES']==GPU
    lock=(root/f'runs/.nli-{GPU}.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert GPU not in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    out.mkdir(parents=True,exist_ok=False)
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    base=root/'runs/nli-4x512-gen01-int05-20261117-v1/training'
    prior=root/'runs/nli-vocabulary-diagnostic-20261201-v1'
    basis=root/'runs/nli-frozen-basis-20261201-v1'
    request=json.loads((base/'request.json').read_text())
    import experiments.nli_paper_control.model as model_module
    assert Path(model_module.__file__).resolve().is_relative_to(base/'source')
    for name,digest in request['source_hashes'].items():
        assert checksum(base/'source'/name)==digest
    path=prior/'compact-4x16-hard-program.pt'
    assert checksum(path)=='42e799750ca6d49829376c64ecb25bc808e6d8fb4719c96e0e14d133a0c26618'
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    cfg=SymbolicConfig(**checkpoint['model_config'])
    g,d=make_pair(cfg,checkpoint['annealing'])
    g.load_state_dict(checkpoint['producer'])
    d.load_state_dict(checkpoint['consumer'])
    set_temperatures(g,d,checkpoint['annealing'],checkpoint['update'])
    before=[module_hash(m) for m in (g,d)]
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.set_grad_enabled(False)
    d.cuda().eval()
    ids=checkpoint['original_symbol_ids']
    inverse={v:i for i,v in enumerate(ids)}
    data=Path(request['data'])
    assert checksum(data/'manifest.json')==request['data_manifest_sha256']
    manifest=json.loads((data/'manifest.json').read_text())

    def array(part,key):
        name=f'{part}.{key}.npy'
        assert checksum(data/name)==manifest['checksums'][name]
        return np.load(data/name,mmap_mode='r')

    original=np.load(prior/'codes.npz')
    indices=original['calibration_indices']
    codes=np.vectorize(inverse.__getitem__)(original['calibration_codes'])
    trainx=array('train_fit','x')
    old=json.loads((basis/'summary.json').read_text())
    provenance=old['state_bank']
    rawpos=provenance['raw_calibration_positions']
    occurrences={inverse[int(k)]:np.array(v) for k,v in provenance['pre_token_calibration_occurrences'].items()}
    episodes=sorted({int(ep) for occ in occurrences.values() for ep,slot in occ})
    lookup={ep:i for i,ep in enumerate(episodes)}

    def step(state,token):
        if isinstance(token,int):
            token=torch.full((len(state),),token,device='cuda',dtype=torch.long)
        hidden=d.positions(state@d.embedding)
        control=d.control.embedding[token][:,None,:]
        for layer in d.transition:
            hidden=layer(hidden,memory=control)
        candidate=(d.readout(hidden)/d.config.temperature).softmax(-1)
        return torch.where((token==0)[:,None,None],state,candidate)

    x=torch.as_tensor(trainx[indices[episodes],3].copy(),device='cuda').long()+1
    state=F.one_hot(x,101).float()
    states=[]
    for k in range(4):
        states.append(state.clone())
        state=step(state,torch.as_tensor(codes[episodes,k],device='cuda'))
    v=F.one_hot(torch.tensor(codes[episodes],device='cuda'),16).float()
    program=Program(v,torch.ones(v.shape[:2],dtype=torch.bool,device='cuda'),cfg.channel)
    assert torch.equal(state.clamp_min(1e-9).log(),d(x,program))
    bank=[F.one_hot(torch.tensor(trainx[indices[rawpos],3].copy(),device='cuda').long()+1,101).float()]
    for t,occ in occurrences.items():
        bank.append(torch.stack([states[int(slot)][lookup[int(ep)]] for ep,slot in occ]))
    bank=torch.cat(bank)
    assert len(bank)==248
    # Deterministic screening subset:32 raw inputs plus one actual pre-token state per symbol.
    screen_idx=np.r_[np.arange(32),128+8*np.arange(15)]
    screen=bank[screen_idx]
    target=torch.stack([step(bank,t) for t in range(1,16)])
    target_hard=target.argmax(-1)
    screen_hard=target_hard[:,screen_idx]
    write(out/'request.json',{'checkpoint_sha256':checksum(path),'source_sha256':checksum(Path(__file__)),
        'data_manifest_sha256':request['data_manifest_sha256'],'training_calibration_seed':20261201,
        'state_bank':provenance,'screen_indices':screen_idx.tolist(),'max_depth':args.max_depth,
        'selection':'exhaustive non-skip sequences up to max_depth; perfect modal agreement on screen then full bank; joint MILP',
        'architecture':'unchanged weights and four-slot execution budget; expanded programs longer than4 counted failed',
        'labels_used_for_dictionary_selection':False,'gpu':GPU})
    np.savez_compressed(out/'training-bank.npz',states=bank.cpu().numpy(),screen_indices=screen_idx)
    candidates=[[] for _ in range(15)]
    # Identity candidates guarantee feasibility and exact baseline recovery.
    for t in range(1,16):
        candidates[t-1].append({'seq':[t],'mae':0.})
    sequences=np.empty((1,0),dtype=np.int16)
    cached=screen[None]
    screened=0
    checked=0
    t0=time.time()
    for depth in range(1,args.max_depth+1):
        nextsequences=np.concatenate([np.repeat(sequences,15,axis=0),np.tile(np.arange(1,16),len(sequences))[:,None]],axis=1)
        nextcached=[]
        for start in range(0,len(nextsequences),16):
            seq=nextsequences[start:start+16]
            parent=torch.tensor(np.arange(start,start+len(seq))//15,device='cuda')
            state=cached[parent]
            tokens=torch.tensor(seq[:,-1],device='cuda').repeat_interleave(len(screen))
            output=step(state.flatten(0,1),tokens).reshape(len(seq),len(screen),20,101)
            if depth<args.max_depth:
                nextcached.append(output)
            modal=output.argmax(-1)
            matches=(modal[:,None]==screen_hard[None]).all(-1).all(-1).cpu().numpy()
            for j,z in enumerate(seq):
                for ti in np.flatnonzero(matches[j]):
                    token=int(ti)+1
                    if token in z:
                        continue
                    screened+=1
                    full=bank
                    for v in z:
                        full=step(full,int(v))
                    checked+=1
                    if torch.equal(full.argmax(-1),target_hard[ti]):
                        candidates[ti].append({'seq':z.tolist(),'mae':float((full-target[ti]).abs().mean())})
            if start%1024==0:
                write(out/'progress.json',{'status':'searching','depth':depth,'sequences_done':start+len(seq),
                    'sequences_at_depth':len(nextsequences),'full_checks':checked,'accepted':sum(map(len,candidates)),
                    'elapsed_seconds':time.time()-t0})
        sequences=nextsequences
        if nextcached:
            cached=torch.cat(nextcached)
        write(out/f'candidates-depth{depth}.json',{'original_ids':ids,'candidates':candidates,
                                               'screen_passes':screened,'full_checks':checked})
        print(json.dumps({'depth':depth,'candidates':sum(map(len,candidates)),'elapsed':time.time()-t0}),flush=True)
    # Binary retained-symbol variables plus one rewrite choice for each original symbol.
    flat=[(t,c) for t,cs in enumerate(candidates,1) for c in cs]
    n=15+len(flat)
    rows=[]
    lows=[]
    highs=[]
    def constraint(items,lo,hi):
        rows.append(items)
        lows.append(lo)
        highs.append(hi)
    for t in range(1,16):
        constraint({15+i:1. for i,(tt,c) in enumerate(flat) if tt==t},1,1)
    for i,(t,c) in enumerate(flat):
        for b in set(c['seq']):
            constraint({15+i:1.,b-1:-1.},-np.inf,0)
    # Every observed training programme must still fit the original four slots.
    for row in np.unique(codes,axis=0):
        counts=np.bincount(row,minlength=16)
        constraint({15+i:float(counts[t]*len(c['seq'])) for i,(t,c) in enumerate(flat) if counts[t]},-np.inf,4)
    mat=lil_matrix((len(rows),n))
    for j,row in enumerate(rows):
        for i,v in row.items():
            mat[j,i]=v
    con=LinearConstraint(mat.tocsr(),np.array(lows),np.array(highs))
    objective=np.r_[np.ones(15),np.zeros(len(flat))]
    primary=milp(objective,integrality=np.ones(n),bounds=Bounds(0,1),constraints=con,options={'time_limit':120})
    assert primary.success,primary.message
    minimum=round(primary.fun)
    # At the minimum size prefer lower training-bank probability distortion, then shorter expansions.
    counts=np.bincount(codes.ravel(),minlength=16)
    secondary=np.r_[np.zeros(15),[counts[t]*(c['mae']+1e-9*len(c['seq'])) for t,c in flat]]
    second=milp(secondary,integrality=np.ones(n),bounds=Bounds(0,1),
                constraints=[con,LinearConstraint(objective[None],minimum,minimum)],options={'time_limit':120,'mip_rel_gap':0.})
    assert second.success,second.message
    mapping={0:[]}
    for i,(t,c) in enumerate(flat):
        if second.x[15+i]>.5:
            assert t not in mapping
            mapping[t]=c['seq']
    retained=sorted({v for z in mapping.values() for v in z})
    assert len(retained)==minimum and len(mapping)==16
    report={'minimum_non_skip_symbols':minimum,'vocabulary_including_skip':minimum+1,
        'optimal_only_within_enumerated_candidates_and_finite_bank':True,
        'primary_bound':float(primary.mip_dual_bound),'primary_gap':float(primary.mip_gap),
        'mapping':{str(ids[t]):[ids[b] for b in z] for t,z in mapping.items()},
        'retained_non_skip_ids':[ids[t] for t in retained], 'generator_alphabet':16,
        'training_bank_exact_modal_agreement':True, 'partitions':{}}
    write(out/'dictionary.json',report)
    # Freeze dictionary before loading any held-out query targets.
    for part in ['val_id','test_id','test_ood']:
        a=np.load(prior/f'compact-{part}.npz')
        original_codes=a['compact_codes']
        baseline=a['compact_predictions']
        expanded=[[v for t in row for v in mapping[int(t)]] for row in original_codes]
        overflow=np.array([len(row)>4 for row in expanded])
        compiled=np.zeros((len(expanded),4),dtype=np.int64)
        for i,row in enumerate(expanded):
            if not overflow[i]:
                compiled[i,:len(row)]=row
        xx=array(part,'x')
        yy=array(part,'y')[:,3:].astype('int16')+1
        predictions=[]
        for start in range(0,len(compiled),128):
            x=torch.as_tensor(xx[start:start+128,3:].copy(),device='cuda').long()+1
            b,q,l=x.shape
            v=F.one_hot(torch.tensor(compiled[start:start+b],device='cuda'),16).float().repeat_interleave(q,0)
            program=Program(v,torch.ones(v.shape[:2],dtype=torch.bool,device='cuda'),cfg.channel)
            predictions.append(d(x.reshape(-1,l),program).argmax(-1).reshape(b,q,l).cpu().numpy().astype('uint8'))
        pred=np.concatenate(predictions)
        correct=(pred==yy).all(-1)&~overflow[:,None]
        was=(baseline==yy).all(-1)
        result={'correct':int(correct.sum()),'queries':int(correct.size),'accuracy':float(correct.mean()),
                'baseline_correct':int(was.sum()),'lost_correct':int((was&~correct).sum()),
                'gained_correct':int((~was&correct).sum()),'changed_predictions':int(((pred!=baseline).any(-1)|overflow[:,None]).sum()),
                'overflow_episodes_counted_wrong':int(overflow.sum()),'max_expanded_steps':max(map(len,expanded))}
        report['partitions'][part]=result
        np.savez_compressed(out/f'{part}.npz',predictions=pred,correct=correct,compiled_codes=compiled,overflow=overflow)
        write(out/'summary.json',report)
        print(json.dumps({'partition':part,**result}),flush=True)
    assert [module_hash(m) for m in (g,d)]==before
    report.update(status='complete',weights_unchanged=True,elapsed_seconds=time.time()-t0,
                  peak_cuda_mib=torch.cuda.max_memory_allocated()/1024**2)
    write(out/'summary.json',report)
    write(out/'progress.json',{'status':'complete','elapsed_seconds':time.time()-t0})


if __name__=='__main__':
    main()
