"""Checkpoint-agnostic replication: training-only library and exhaustive protocol probes."""
from __future__ import annotations
import argparse,json,shutil,time
from collections import Counter
from dataclasses import replace
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from primitive_semantics_nli import Executor,ROOT,DATA,normal_form,apply_form,score
from experiments.nli_paper_control.model import make_pair,set_temperatures
from experiments.nli_paper_control.data import checksum
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import write_json,module_hash


def prefix_requires_pairs(active_count, calibration_identity):
    """Large libraries route by calibration identity before executing suffixes."""
    return active_count <= 64 or calibration_identity >= .99


def identity_protocol_candidate(calibration_identity, calibration_fit, calibration_disagreement):
    """Selection deliberately has no held-out input or score argument."""
    return calibration_identity >= .99 and calibration_fit >= .999 and calibration_disagreement >= .5


def pair_requires_heldout(active_count, calibration_identity, calibration_fit, calibration_disagreement):
    return active_count <= 64 or identity_protocol_candidate(
        calibration_identity, calibration_fit, calibration_disagreement)


class FullExecutor(Executor):
    def __init__(self,checkpoint,device):
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False);self.update=saved['update'];cfg=SymbolicConfig(**saved['model_config']);self.g,self.d=make_pair(cfg,saved['config']['annealing']);self.g.load_state_dict(saved['producer']);self.d.load_state_dict(saved['consumer']);self.temperatures=set_temperatures(self.g,self.d,saved['config']['annealing'],saved['update']);self.g=self.g.to(device).eval();self.d=self.d.to(device).eval();self.device=device;self.dtype=self.d.embedding.dtype;self.original_ids=list(range(cfg.alphabet_size));self.reverse={i:i for i in self.original_ids};self.hash=module_hash(self.d);self.ghash=module_hash(self.g);self.d.config=replace(self.d.config,program_length=64)
    def step(self,state,original_token):
        if original_token == 0:
            return state
        hidden = self.d.positions(state @ self.d.embedding)
        # Match official values@embedding layout; zero-stride broadcasts can select
        # different CUDA reduction kernels despite algebraically equal controls.
        control = self.d.control.embedding[original_token][None,None].expand(len(state),1,-1).contiguous()
        for layer in self.d.transition:
            hidden = layer(hidden,memory=control)
        return (self.d.readout(hidden)/self.d.config.temperature).softmax(-1)

    def verify(self,x,code):
        ids=torch.tensor([code or [0]],device=self.device).expand(len(x),-1);values=F.one_hot(ids,len(self.original_ids)).float();p=Program(values,torch.ones(values.shape[:2],device=self.device,dtype=torch.bool),'relaxed');a=self.d(torch.tensor(x,device=self.device).long()+1,p).exp();b=self.macro(self.state(x),code);torch.testing.assert_close(a,b,atol=2e-7,rtol=2e-6);assert torch.equal(a.argmax(-1),b.argmax(-1));return {'code':code,'max_abs_probability_difference':float((a-b).abs().max()),'argmax_equal':True}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True);torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False;ex=FullExecutor(args.checkpoint,args.device)
    calibration_indices=np.load(ROOT/'runs/nli-vocabulary-diagnostic-20261201-v1/codes.npz')['calibration_indices'];tx=np.load(DATA/'train_fit.x.npy',mmap_mode='r');ty=np.load(DATA/'train_fit.y.npy',mmap_mode='r');codes=[]
    for start in range(0,len(calibration_indices),128):
        ix=calibration_indices[start:start+128];sx=torch.tensor(np.array(tx[ix,:3]),device=args.device).long()+1;sy=torch.tensor(np.array(ty[ix,:3]),device=args.device).long()+1;codes.append(ex.g(sx,sy).values.argmax(-1).cpu().numpy())
    codes=np.concatenate(codes);active=sorted(set(int(t) for t in codes.flat));library=sorted(set(tuple(int(t) for t in row if t) for row in codes));labels=np.load(DATA/'train_fit.evaluator.npy',mmap_mode='r')[calibration_indices];functions=json.loads((DATA/'functions.evaluator.json').read_text());taskmacros={}
    for task in sorted(set(labels)):
        counts=Counter(tuple(int(t) for t in row if t) for row in codes[labels==task]);code,n=counts.most_common(1)[0];p,k=json.loads(functions[int(task)]['canonical_source']);taskmacros[functions[int(task)]['witness'][0]]={'task_id':int(task),'code':code,'count':n,'permutation':p,'offset':k}
    rng=np.random.default_rng(2026120315);cal=rng.integers(0,100,(256,20));test=rng.integers(0,100,(1024,20));binary=rng.choice([0,99],size=(256,20));sets={'iid':test,'binary':binary,'constants':np.repeat(np.arange(100)[:,None],20,axis=1)}
    np.savez_compressed(args.output/'training-codes.npz',indices=calibration_indices,codes=codes);np.savez_compressed(args.output/'inputs.npz',calibration=cal,**sets)
    write_json(args.output/'request.json',{'checkpoint':str(args.checkpoint),'checkpoint_update':ex.update,'checkpoint_sha256':checksum(args.checkpoint),'source_sha256':checksum(__file__),'seed':2026120315,'temperatures':ex.temperatures,'active_symbols':active,'unlabelled_library':library,'task_macros_for_annotation_only':taskmacros,'heldout_pair_policy': 'All pairs when <=64 active symbols. Above64, test all suffixes only after a prefix passes calibration modal identity>=.99, then held-out causal tests for all qualified pairs. All prefix criteria and evaluated pairs retained.', 'protocol_detection':'All active non-skip prefixes/suffixes. Candidate requires prefix calibration modal identity>=.99, composed permutation-offset fit>=.999, and composed versus bare suffix disagreement>=.5. Tag index and epsilon estimated only from prefix residual calibration distributions.'})
    checks=[ex.verify(cal[:8],list(code)) for code in library]
    write_json(args.output/'forward-audit.json',{'checks':checks,'absolute_tolerance':2e-7,'relative_tolerance':2e-6,'exact_argmax_required':True,'control_layout':'Contiguous, matching official dense control embedding output.'})
    results={'symbols':{},'task_macros':{},'prefix_ledger':[],'protocols':[]};arrays={};starttime=time.time()
    def save():
        results.update(elapsed_seconds=time.time()-starttime,weights_unchanged=module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash);write_json(args.output/'summary.json',results)
    for token in active:
        prediction=ex.execute(cal,[token]);form=normal_form(cal,prediction);rows={}
        for name,x in sets.items():
            pred=ex.execute(x,[token]);arrays[f'symbol_{token}_{name}']=pred;rows[name]=score(pred,apply_form(x,form))
        results['symbols'][str(token)]={'form':form,'scores':rows,'calibration_modal_identity':float(np.all(prediction==cal,-1).mean())}
    eligible=[]
    for name,m in taskmacros.items():
        prediction=ex.execute(cal,m['code']);calaccuracy=score(prediction,apply_form(cal,m))['list_accuracy'];rows={}
        if calaccuracy>=.95:eligible.append(name)
        for distribution,x in sets.items():
            for hard in [False,True]:
                pred=ex.execute(x,m['code'],hard_each=hard);condition='hard_each' if hard else 'soft';arrays[f'macro_{name}_{distribution}_{condition}']=pred;rows[f'{distribution}_{condition}']=score(pred,apply_form(x,m))
        results['task_macros'][name]={'code':m['code'],'calibration_accuracy':calaccuracy,'scores':rows}
    save()
    # Probe every active prefix, including nonidentity prefixes; record identity-family eligibility.
    for prefix in [t for t in active if t]:
        pcal=ex.step(ex.state(cal),prefix);modal=pcal.argmax(-1);mask=F.one_hot(modal,101).bool();residual=pcal.masked_fill(mask,0);template=residual.mean((0,1));tag=int(template.argmax());epsilon=float(residual.sum(-1).mean());identity=float((modal==torch.tensor(cal+1,device=ex.device)).all(-1).float().mean())
        prefix_eligible = prefix_requires_pairs(len(active), identity)
        results['prefix_ledger'].append({'prefix':prefix,'modal_identity':identity,'passes_identity_criterion':identity>=.99,'suffix_pairs_evaluated':prefix_eligible,'tag_categorical_index':tag,'epsilon':epsilon})
        if not prefix_eligible:
            save()
            continue
        ptest=torch.cat([ex.step(ex.state(test[s:s+128]),prefix) for s in range(0,len(test),128)]);hard=ex.harden(ptest);tagged=hard*(1-epsilon)+F.one_hot(torch.tensor(tag,device=ex.device),101)*epsilon;uniform=hard*(1-epsilon)+torch.ones_like(hard)*(epsilon/101)
        for suffix in [t for t in active if t]:
            composed=ex.step(pcal,suffix).argmax(-1).cpu().numpy()-1;bare=ex.execute(cal,[suffix]);form=normal_form(cal,composed);disagreement=float(np.any(composed!=bare,-1).mean());candidate=identity_protocol_candidate(identity, form['calibration_token_accuracy'], disagreement)
            row={'prefix':prefix,'suffix':suffix,'prefix_modal_identity':identity,'tag_integer':tag-1,'tag_categorical_index':tag,'epsilon':epsilon,'fit':form,'bare_suffix_disagreement':disagreement,'identity_protocol_candidate':candidate,'conditions':{}}
            heldout_eligible = pair_requires_heldout(len(active), identity, form['calibration_token_accuracy'], disagreement)
            row['heldout_evaluated'] = heldout_eligible
            conditions = [('native',ptest),('hard',hard),('fixed_tag',tagged),('uniform',uniform)] if heldout_eligible else []
            for condition,state in conditions:
                pred=torch.cat([ex.step(state[s:s+128],suffix).argmax(-1) for s in range(0,len(test),128)]).cpu().numpy()-1;arrays[f'pair_{prefix}_{suffix}_{condition}']=pred;row['conditions'][condition]={'fitted_function':score(pred,apply_form(test,form)),'modal_preserved_vs_prefix':float((state.argmax(-1)==ptest.argmax(-1)).all(-1).float().mean())}
            results['protocols'].append(row)
        save();print('prefix',prefix,'identity',identity,'tag',tag-1,'epsilon',epsilon,flush=True)
    # All23 operation pairs retained; calibration competence filter reported separately.
    x=rng.integers(0,100,(128,20));names=list(taskmacros);composition=[]
    for a in names:
        first=ex.macro(ex.state(x),taskmacros[a]['code']);firsthard=ex.macro(ex.state(x),taskmacros[a]['code'],True)
        for b in names:
            target=apply_form(apply_form(x,taskmacros[a]),taskmacros[b]);row={'first':a,'second':b,'eligible':a in eligible and b in eligible}
            for condition,state,each in [('soft',first,False),('boundary_hard',ex.harden(first),False),('every_token_hard',firsthard,True)]:
                pred=ex.macro(state,taskmacros[b]['code'],each).argmax(-1).cpu().numpy()-1;arrays[f'composition_{a}_{b}_{condition}']=pred;row[condition]=score(pred,target)
            composition.append(row)
    arrays['composition_input']=x;np.savez_compressed(args.output/'predictions.npz',**arrays);results.update(composition={'eligible':eligible,'rows':composition},status='complete',protocol_ledger={'potential_pairs':len([t for t in active if t])**2,'calibration_pairs_evaluated':len(results['protocols']),'prefixes_rejected_without_pair_execution':sum(not r['suffix_pairs_evaluated'] for r in results['prefix_ledger']),'calibration_qualified':sum(r['identity_protocol_candidate'] for r in results['protocols']),'heldout_evaluated':sum(r['heldout_evaluated'] for r in results['protocols']),'calibration_rejected':sum(not r['identity_protocol_candidate'] for r in results['protocols']),'scope':'Identity-protocol detector, not an exhaustive guarantee of no other mechanisms.'});save();shutil.copy(__file__,args.output/'executed_source.py')
    print(json.dumps({'active':active,'eligible':eligible,'protocol_candidates':[(r['prefix'],r['suffix']) for r in results['protocols'] if r['identity_protocol_candidate']]}))
if __name__=='__main__':main()
