"""Prospective boundary hardening test for the newly discovered HT macro."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,torch
from primitive_semantics_nli import Executor,training_macros,apply_form,ROOT,score
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
 torch.set_num_threads(2);torch.set_grad_enabled(False);ex=Executor(args.device);rng=np.random.default_rng(2026120313);sets={'iid':rng.integers(0,100,(1024,20)),'binary':rng.choice([0,99],size=(256,20)),'constants':np.repeat(np.arange(100)[:,None],20,axis=1)}
 macros=training_macros();discovery=json.loads((ROOT/'runs/primitive-semantics-modes-20261203-v1/summary.json').read_text());form=next(r['form'] for r in discovery['rows'] if r['token']==433 and r['mode']=='prefix433');macros['HT']={'code':[433,433],**form};pairs=[('HT',n) for n in macros]+[(n,'HT') for n in macros if n!='HT'];rows=[];arrays={}
 for distribution,x in sets.items():
  arrays[f'input_{distribution}']=x
  for a,b in pairs:
   target=apply_form(apply_form(x,macros[a]),macros[b]);outputs={k:[] for k in ['soft','boundary_hard','internal_HT_hard']}
   for start in range(0,len(x),128):
    base=ex.state(x[start:start+128]);first=ex.macro(base,macros[a]['code']);outputs['soft'].append(ex.macro(first,macros[b]['code']).argmax(-1).cpu().numpy()-1);outputs['boundary_hard'].append(ex.macro(ex.harden(first),macros[b]['code']).argmax(-1).cpu().numpy()-1)
    state=base
    for which,name in enumerate([a,b]):
     for j,token in enumerate(macros[name]['code']):
      state=ex.step(state,token)
      if name=='HT' and j==0 and (a!='HT' or which==0):state=ex.harden(state)
    outputs['internal_HT_hard'].append(state.argmax(-1).cpu().numpy()-1)
   for condition,pieces in outputs.items():
    pred=np.concatenate(pieces);arrays[f'{distribution}_{a}_{b}_{condition}']=pred;rows.append({'distribution':distribution,'first':a,'second':b,'condition':condition,**score(pred,target)})
 np.savez_compressed(args.output/'arrays.npz',**arrays);write_json(args.output/'summary.json',{'seed':2026120313,'form_source_sha256':checksum(ROOT/'runs/primitive-semantics-modes-20261203-v1/summary.json'),'HT_form':form,'rows':rows,'weights_unchanged':module_hash(ex.d)==ex.hash,'source_sha256':checksum(__file__),'control':'Boundary and internal_HT each project exactly once; for HT,HT internal_HT projects first prefix only.'});shutil.copy(__file__,args.output/'executed_source.py');print(json.dumps(rows))
if __name__=='__main__':main()
