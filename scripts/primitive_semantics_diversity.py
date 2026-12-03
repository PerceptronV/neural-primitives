"""Control input diversity while retaining uniform single-position marginals."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,torch
from primitive_semantics_nli import Executor,training_macros,apply_form,score
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
 torch.set_num_threads(2);torch.set_grad_enabled(False);ex=Executor(args.device);rng=np.random.default_rng(2026120308);sets={}
 for k in [1,2,4,8,16,20]:
  lists=[]
  for _ in range(512):
   values=rng.choice(100,k,replace=False);indices=np.concatenate([np.arange(k),rng.integers(0,k,20-k)]);rng.shuffle(indices);lists.append(values[indices])
  sets[str(k)]=np.array(lists)
 sets['iid']=rng.integers(0,100,(512,20));macros=training_macros();rows=[];arrays={}
 for k,x in sets.items():
  arrays[f'input_{k}']=x
  for name,m in macros.items():
   pred=ex.execute(x,m['code']);target=apply_form(x,m);arrays[f'{k}_{name}']=pred;rows.append({'distinct_values':k,'macro':name,**score(pred,target),'identity_accuracy':score(pred,x)['list_accuracy']})
 np.savez_compressed(args.output/'arrays.npz',**arrays);write_json(args.output/'summary.json',{'seed':2026120308,'sampling':'k uniformly sampled distinct values; each appears at least once; remaining positions uniformly sampled from selected values; positions randomly permuted. Single-position marginal is uniform by symmetry.','records':rows,'weights_unchanged':module_hash(ex.d)==ex.hash,'source_sha256':checksum(__file__)})
 shutil.copy(__file__,args.output/'executed_source.py');print(json.dumps(rows))
if __name__=='__main__':main()
