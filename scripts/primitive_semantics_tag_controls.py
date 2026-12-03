"""Fresh-input exhaustive tag-value controls and structured-input intervention."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from primitive_semantics_nli import Executor,training_macros,apply_form,ROOT,score
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(2);torch.set_grad_enabled(False);ex=Executor(args.device)
 prior=json.loads((ROOT/'runs/primitive-semantics-flag-20261203-v1/summary.json').read_text());eps=prior['calibrated_epsilon'];tag=prior['tag_value'];rng=np.random.default_rng(2026120307)
 sets={'iid':rng.integers(0,100,(256,20)),'binary':rng.choice([0,99],size=(256,20)),'constants':np.repeat(np.arange(100)[:,None],20,axis=1)}
 macros=training_macros();suffixes={84:'P',56:'R2',179:'R4',475:'R5'};records=[];arrays={}
 for name,x in sets.items():
  base=ex.state(x);native=ex.step(base,433);arrays[f'input_{name}']=x
  for token,task in suffixes.items():
   target=apply_form(x,macros[task]);arrays[f'target_{name}_{token}']=target
   tags=range(101) if name=='iid' else [tag+1]
   variants=[('native',native),('hard',base)]+[(f'tag_{v-1}',base*(1-eps)+F.one_hot(torch.tensor(v,device=args.device),101)*eps) for v in tags]
   for condition,state in variants:
    pred=ex.step(state,token).argmax(-1).cpu().numpy()-1;arrays[f'{name}_{token}_{condition}']=pred
    records.append({'distribution':name,'token':token,'task':task,'condition':condition,**score(pred,target)})
 np.savez_compressed(args.output/'arrays.npz',**arrays)
 write_json(args.output/'summary.json',{'seed':2026120307,'epsilon':eps,'tag_calibration_source_sha256':checksum(ROOT/'runs/primitive-semantics-flag-20261203-v1/summary.json'),'records':records,'weights_unchanged':module_hash(ex.d)==ex.hash,'source_sha256':checksum(__file__)})
 shutil.copy(__file__,args.output/'executed_source.py')
 print(json.dumps([r for r in records if r['condition'] in ['native','hard','tag_3']]))
if __name__=='__main__':main()
