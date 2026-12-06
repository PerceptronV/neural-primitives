"""Calibrated two-mode finite-state surrogate with full-alphabet coverage audit."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from primitive_semantics_nli import Executor,normal_form,apply_form,ROOT
from primitive_semantics_search import transition
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
 torch.set_num_threads(2);torch.set_grad_enabled(False);ex=Executor(args.device);rng=np.random.default_rng(2026120311)
 prior=json.loads((ROOT/'runs/primitive-semantics-flag-20261203-v1/summary.json').read_text());eps=prior['calibrated_epsilon'];tag=prior['tag_value']+1
 cal=rng.integers(0,100,(256,20));heldout=rng.integers(0,100,(512,20));marker=F.one_hot(torch.tensor(tag,device=ex.device),101)
 def canonical(x,mode):
  state=ex.state(x)
  return state if not mode else state*(1-eps)+marker*eps
 def mode_measure(state):
  modal=state.argmax(-1);tail=state[:,:,tag]*(modal!=tag);return tail.mean(-1)
 table={};rows=[];continuations=[];arrays={'calibration':cal,'heldout':heldout};started=time.time()
 for mode in [0,1]:
  for token in ex.original_ids:
   state=ex.step(canonical(cal,mode),token);pred=state.argmax(-1).cpu().numpy()-1;form=normal_form(cal,pred)
   flags=(mode_measure(state)>eps/2).cpu().numpy();nxt=int(flags.mean()>=.5);consistency=float((flags==nxt).mean());covered=form['calibration_token_accuracy']>=.999 and consistency>=.99
   entry={'token':token,'mode':mode,'form':form,'next_mode':nxt,'next_mode_consistency':consistency,'mean_flag_mass':float(mode_measure(state).mean()),'covered':covered};table[(token,mode)]=entry;rows.append(entry)
   state=ex.step(canonical(heldout,mode),token);decoded=state.argmax(-1).cpu().numpy()-1;reconstructed=canonical(decoded,nxt);arrays[f'{token}_{mode}_decoded']=decoded
   for suffix in ex.original_ids:
    actual=ex.step(state,suffix).argmax(-1).cpu().numpy()-1;surrogate=ex.step(reconstructed,suffix).argmax(-1).cpu().numpy()-1
    continuations.append({'token':token,'mode':mode,'suffix':suffix,'covered':covered,'exact_agreement':float(np.all(actual==surrogate,-1).mean()),'token_agreement':float((actual==surrogate).mean())})
    arrays[f'{token}_{mode}_{suffix}_actual']=actual;arrays[f'{token}_{mode}_{suffix}_canonical']=surrogate
 write_json(args.output/'calibration.json',{'epsilon':eps,'tag_integer':tag-1,'rows':rows,'continuations':continuations,'seed':2026120311,'source_sha256':checksum(__file__)})
 # Freeze code sequence selection independently of neural outcomes.
 lengths=rng.integers(1,9,4096);codes=[tuple(int(t) for t in rng.choice(ex.original_ids[1:],int(n))) for n in lengths]
 write_json(args.output/'codes.json',[list(c) for c in codes]);summaries=[];data={}
 for distribution in ['iid','binary','constants']:
  if distribution=='iid':x=rng.integers(0,100,(4096,4,20))
  elif distribution=='binary':x=rng.choice([0,99],size=(4096,4,20))
  else:x=np.repeat(rng.integers(0,100,(4096,4,1)),20,-1)
  predicted={k:np.empty_like(x) for k in ['one_mode','two_mode']};coverage=np.empty(4096,bool);actual=[]
  for start in range(0,len(codes),64):
   chunk=codes[start:start+64];state=ex.state(x[start:start+64].reshape(-1,20)).reshape(len(chunk),4,20,101)
   actual.append(transition(ex,state,chunk).argmax(-1).cpu().numpy()-1)
  actual=np.concatenate(actual)
  for i,code in enumerate(codes):
   for kind in predicted:
    values=x[i].copy();mode=0;valid=True
    for token in code:
     entry=table[(token,mode)];valid &= entry['covered'];values=apply_form(values,entry['form']);mode=entry['next_mode'] if kind=='two_mode' else 0
    predicted[kind][i]=values
    if kind=='two_mode':coverage[i]=valid
  data[f'{distribution}_x']=x;data[f'{distribution}_actual']=actual;data[f'{distribution}_coverage']=coverage
  for kind,pred in predicted.items():
   exact=np.all(pred==actual,-1);data[f'{distribution}_{kind}']=pred
   summaries.append({'distribution':distribution,'surrogate':kind,'programmes':len(codes),'queries':exact.size,'coverage_programmes':int(coverage.sum()),'coverage_fraction':float(coverage.mean()),'all_exact_agreement':float(exact.mean()),'covered_exact_agreement':float(exact[coverage].mean()),'token_agreement':float((pred==actual).mean())})
 np.savez_compressed(args.output/'calibration-arrays.npz',**arrays);np.savez_compressed(args.output/'sequence-arrays.npz',**data)
 write_json(args.output/'summary.json',{'rows':summaries,'calibration_covered_transitions':sum(r['covered'] for r in rows),'total_transitions':len(rows),'weights_unchanged':module_hash(ex.d)==ex.hash,'elapsed_seconds':time.time()-started});shutil.copy(__file__,args.output/'executed_source.py');print(json.dumps(summaries))
if __name__=='__main__':main()
