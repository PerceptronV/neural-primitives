"""Posthoc unlabelled single/pair library discovery with matched boundary policies."""
import argparse,json,itertools,shutil,time
from pathlib import Path
import numpy as np,torch
from primitive_semantics_nli import Executor,ROOT,DATA,normal_form,apply_form
from primitive_semantics_compile import compile_library
from primitive_semantics_search import score_programmes
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True);torch.set_num_threads(2);torch.set_grad_enabled(False);ex=Executor(args.device);rng=np.random.default_rng(2026120317);cal=rng.integers(0,100,(256,20));test=rng.integers(0,100,(512,20));tokens=[t for t in ex.original_ids if t];candidates=[(t,) for t in tokens]+list(itertools.product(tokens,repeat=2));forms=[];fits=[]
 for code in candidates:
  pred=ex.execute(cal,code);form=normal_form(cal,pred);testpred=ex.execute(test,code);keep=form['calibration_token_accuracy']>=.999;fits.append({'code':code,'form':form,'included_by_calibration':keep,'heldout_exact':float(np.all(testpred==apply_form(test,form),-1).mean())})
  if keep:forms.append(((tuple(form['permutation']),form['offset']),code))
 compiled=compile_library(forms,4);perms=np.array([k[0] for k in compiled]);offsets=np.array([k[1] for k in compiled]);plans=list(compiled.values())
 write_json(args.output/'request.json',{'seed':2026120317,'candidate_phrases':len(candidates),'included_phrases':len(forms),'symbolic_functions':len(compiled),'fits':fits,'policy':'Posthoc discovered library. Fit all15active singletons and225pairs on256 probes; include calibration token agreement>=.999 only; heldout512 not used for inclusion. Explicit permutation-plus-offset bias. Same compiled candidatepool/top8 support-Hamming candidates for soft and boundary policies; each selects by own supportNLL.','source_sha256':checksum(__file__)})
 write_json(args.output/'library.json',[{'permutation':k[0],'offset':k[1],'code':v[0],'path':v[1]} for k,v in compiled.items()]);np.savez_compressed(args.output/'probes.npz',calibration=cal,heldout=test)
 base=ROOT/'runs/primitive-semantics-search-20261203-v1';request=json.loads((base/'request.json').read_text());records=request['historical']+[{'index':i,'partition':'independent'} for i in range(200)];arrays={p:{k:np.load(DATA/f'{p}.{k}.npy',mmap_mode='r') for k in ['x','y']} for p in ['test_id','test_ood']};arrays['independent']=dict(np.load(base/'independent-data.npz'))
 def execute_plan(x,path,boundary):
  state=ex.state(x)
  for i,j in enumerate(path):
   state=ex.macro(state,forms[j][1])
   if boundary and i<len(path)-1:state=ex.harden(state)
  return state
 for ordinal,row in enumerate(records):
  a=arrays[row['partition']];x=np.array(a['x'][row['index']]);y=np.array(a['y'][row['index']]);pred=(x[:3][:,perms]+offsets[None,:,None])%100;distance=(pred!=y[:3,None,:]).sum((0,2));top=np.argsort(distance,kind='stable')[:8];selectedplans=[plans[i] for i in top];result={'ordinal':ordinal,**row,'candidate_indices':top.tolist(),'candidate_codes':[list(p[0]) for p in selectedplans],'methods':{}}
  for boundary in [False,True]:
   tick=time.perf_counter();target=torch.tensor(y[:3]+1,device=ex.device).long();losses=[]
   for code,path in selectedplans:
    state=execute_plan(x[:3],path,boundary);losses.append(float(-state.gather(-1,target[...,None]).clamp_min(1e-9).log().mean()))
   best=int(np.argmin(losses));code,path=selectedplans[best];query=execute_plan(x[3:],path,boundary).argmax(-1).cpu().numpy()-1;counter=execute_plan(x[3:],path,not boundary).argmax(-1).cpu().numpy()-1
   result['methods']['boundary' if boundary else 'soft']={'code':code,'path':[forms[j][1] for j in path],'support_nll':losses[best],'all_support_nll':losses,'selected_candidate':best,'correct':int(np.all(query==y[3:],-1).sum()),'queries':3,'prediction':query.tolist(),'same_programme_other_policy_correct':int(np.all(counter==y[3:],-1).sum()),'seconds':time.perf_counter()-tick,'neural_candidates':8,'symbolic_candidates':len(compiled),'symbolic_support_errors':int(distance[top[best]])}
  with (args.output/'records.jsonl').open('a') as stream:stream.write(json.dumps(result)+'\n')
  if ordinal%100==0:print(ordinal,{k:v['correct'] for k,v in result['methods'].items()},flush=True)
 write_json(args.output/'verification.json',{'records':len(records),'weights_unchanged':module_hash(ex.d)==ex.hash});shutil.copy(__file__,args.output/'executed_source.py')
if __name__=='__main__':main()
