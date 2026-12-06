"""Fit every active symbol under bare and synthetic-tag input protocols."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from primitive_semantics_nli import Executor,normal_form,apply_form,ROOT,score
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
 torch.set_num_threads(2);torch.set_grad_enabled(False);ex=Executor(args.device);rng=np.random.default_rng(2026120310);cal=rng.integers(0,100,(256,20));test=rng.integers(0,100,(1024,20));prior=json.loads((ROOT/'runs/primitive-semantics-flag-20261203-v1/summary.json').read_text());eps=prior['calibrated_epsilon'];tag=prior['tag_value']+1
 arrays={'calibration':cal,'test':test};rows=[]
 for token in ex.original_ids:
  for mode in ['bare','tagged','prefix433','prefix437']:
   outputs=[]
   for x in [cal,test]:
    pieces=[]
    for start in range(0,len(x),128):
     state=ex.state(x[start:start+128])
     if mode=='tagged':state=state*(1-eps)+F.one_hot(torch.tensor(tag,device=ex.device),101)*eps
     if mode.startswith('prefix'):state=ex.step(state,int(mode[6:]))
     pieces.append(ex.step(state,token).argmax(-1).cpu().numpy()-1)
    outputs.append(np.concatenate(pieces))
   form=normal_form(cal,outputs[0]);rows.append({'token':token,'mode':mode,'form':form,'heldout':score(outputs[1],apply_form(test,form))});arrays[f'{token}_{mode}_calibration']=outputs[0];arrays[f'{token}_{mode}_test']=outputs[1]
 np.savez_compressed(args.output/'arrays.npz',**arrays);write_json(args.output/'summary.json',{'seed':2026120310,'epsilon':eps,'tag_integer':tag-1,'rows':rows,'weights_unchanged':module_hash(ex.d)==ex.hash,'source_sha256':checksum(__file__)});shutil.copy(__file__,args.output/'executed_source.py')
 print(json.dumps(rows))
if __name__=='__main__':main()
