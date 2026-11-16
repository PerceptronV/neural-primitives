"""Measure Gumbel versus deterministic code/execution mismatch without updates."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from diagnose_nli_cold_failure import DATA, ROOT, TRAIN, load, pair

from experiments.nli_paper_control.data import checksum
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parent',type=Path,required=True);parser.add_argument('--name',default='noise');parser.add_argument('--steps',type=int,nargs='+',default=[100000]);args=parser.parse_args()
    if len(set(args.steps)) != len(args.steps) or any(step <= 0 for step in args.steps):
        parser.error('Checkpoint steps must be distinct positive integers')
    root=args.parent;out=root/args.name;out.mkdir(exist_ok=False);shutil.copyfile(__file__,out/Path(__file__).name)
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    ix=np.array(json.loads((root/'request.json').read_text())['subset_indices'])
    x=torch.from_numpy(np.load(DATA/'val_id.x.npy')[ix].copy()).long()+1
    y=torch.from_numpy(np.load(DATA/'val_id.y.npy')[ix].copy()).long()+1
    reports=[];sampling=[];checkpoint_hashes={}
    write_json(out/'request.json',{'steps':args.steps,'seeds':[20261116,20261117,20261118],'parent_request_sha256':checksum(root/'request.json'),'subset_indices':ix.tolist(),'script_sha256':checksum(Path(__file__)),'data_manifest_sha256':checksum(DATA/'manifest.json'),'threads':4,'device':'cpu','support_pairs':3,'queries_per_episode':3})
    manifest=json.loads((DATA/'manifest.json').read_text())
    for name in ['val_id.x.npy','val_id.y.npy']:
        assert checksum(DATA/name)==manifest['checksums'][name]
    with torch.no_grad():
        for step in args.steps:
            payload,path=load(step);p,c=pair(payload)
            checkpoint_hashes[str(path)]=checksum(path)
            for name,expected in payload['source_hashes'].items():
                assert checksum(TRAIN/'source'/name)==expected and checksum(ROOT/name)==expected
            assert all(m.p == 0 for model in (p,c) for m in model.modules() if isinstance(m,torch.nn.Dropout))
            assert all(m.dropout == 0 for model in (p,c) for m in model.modules() if isinstance(m,torch.nn.MultiheadAttention))
            deterministic=p(x[:,:3],y[:,:3]);scores=deterministic.diagnostics['normalised_scores']
            categorical=scores.softmax(-1)
            modal=deterministic.values.argmax(-1)
            probability=categorical.gather(-1,modal[...,None]).squeeze(-1)
            sampling.append({'step':step,'validation_mean_max_probability':float(deterministic.values.max(-1).values.mean()),
                'expected_training_slot_argmax_disagreement':float((1-probability).mean()),
                'expected_training_program_argmax_disagreement':float((1-probability.prod(-1)).mean()),
                'sampling_distribution':'Gumbel argmax has softmax(normalised_scores) probabilities, independent of relaxation temperature'})
            for producer_noise,consumer_noise in [(False,False),(True,False),(False,True),(True,True)]:
                for seed in [20261116,20261117,20261118]:
                    torch.manual_seed(seed);p.train(producer_noise);c.train(consumer_noise)
                    v=p(x[:,:3],y[:,:3]).values;predictions=[];nll=[]
                    for start in range(0,len(x),64):
                        xx=x[start:start+64,3:];yy=y[start:start+64,3:];b,queries,length=xx.shape
                        values=v[start:start+b].repeat_interleave(queries,0)
                        program=Program(values,torch.ones(values.shape[:2],dtype=torch.bool),'relaxed')
                        lp=c(xx.reshape(-1,length),program).log_softmax(-1)
                        predictions.append(lp.argmax(-1).reshape(b,queries,length));nll.append(-lp.gather(-1,yy.reshape(-1,length)[...,None]).squeeze(-1))
                    pred=torch.cat(predictions);correct=pred.eq(y[:,3:])
                    report={'step':step,'producer_noise':producer_noise,'consumer_noise':consumer_noise,'seed':seed,'exact_accuracy':float(correct.all(-1).float().mean()),'token_accuracy':float(correct.float().mean()),'nll':float(torch.cat(nll).mean()),'slot_argmax_disagreement':float((v.argmax(-1)!=modal).float().mean()),'program_argmax_disagreement':float((v.argmax(-1)!=modal).any(-1).float().mean())}
                    reports.append(report)
                    np.savez_compressed(out/f'step{step}-p{producer_noise}-c{consumer_noise}-seed{seed}.npz',predictions=pred.numpy(),nll=torch.cat(nll).numpy(),program_values=v.numpy(),indices=ix)
            assert module_hash(p)==payload['producer_hash'] and module_hash(c)==payload['consumer_hash']
            write_json(out/'sampling-mismatch.json',sampling);write_json(out/'factorial-noise.json',reports)
            write_json(out/'checkpoint-hashes.json',checkpoint_hashes)
            write_json(out/'status.json',{'status':'running','completed_steps':[r['step'] for r in sampling],'requested_steps':args.steps})
            print(json.dumps({'completed_step':step,'completed_conditions':len(reports)}),flush=True)
    write_json(out/'sampling-mismatch.json',sampling);write_json(out/'factorial-noise.json',reports)
    write_json(out/'status.json',{'status':'complete','frozen_weights_verified':True,'steps':args.steps,'episodes':len(ix),'queries':len(ix)*3,'seeds':[20261116,20261117,20261118],'dropout_zero_verified':True,'note':'Validation support/query layout; training channel noise only, no optimiser or training minibatch reproduction'})
    print(json.dumps({'sampling':sampling,'noise':reports},indent=2))


if __name__=='__main__':
    main()
