"""Causal tests of the submodal mode flag, calibrated independently of test inputs."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from primitive_semantics_nli import Executor,ROOT,training_macros,apply_form,score
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
 torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
 ex=Executor(args.device);rng=np.random.default_rng(2026120306);cal=rng.integers(0,100,(256,20));x=rng.integers(0,100,(1024,20));base=ex.state(x)
 pcal=ex.step(ex.state(cal),433);mask=F.one_hot(pcal.argmax(-1),101).bool();tail=pcal.masked_fill(mask,0)
 template=tail.mean((0,1));template=template/template.sum();tag=int(template.argmax());eps=float(tail.sum(-1).mean())
 prefix=torch.cat([ex.step(base[s:s+128],433) for s in range(0,len(x),128)])
 hard=ex.harden(prefix);residual=prefix-hard*prefix.max(-1,keepdim=True).values;mass=residual.sum(-1,keepdim=True)
 q=residual/mass.clamp_min(1e-20);donor=torch.roll(q,1,0);donor=donor.masked_fill(hard.bool(),0);donor=donor/donor.sum(-1,keepdim=True).clamp_min(1e-20)
 perm=torch.randperm(101,generator=torch.Generator().manual_seed(2026120306),device='cpu').to(args.device)
 shuffled=q[:,:,perm];shuffled=shuffled.masked_fill(hard.bool(),0);shuffled=shuffled/shuffled.sum(-1,keepdim=True).clamp_min(1e-20)
 variants={'native':prefix,'hard':hard,'tail_donor':hard*(1-mass)+donor*mass,'tail_value_shuffle':hard*(1-mass)+shuffled*mass,
  'template_native_mass':hard*(1-mass)+template*mass,'fixed_tag_native_mass':hard*(1-mass)+F.one_hot(torch.tensor(tag,device=args.device),101)*mass}
 grid=[0.,1e-7,1e-6,1e-5,1e-4,3e-4,.001,.003,.01,.03,.1,eps]
 for e in grid:
  variants[f'template_{e:.9g}']=base*(1-e)+template*e
  variants[f'fixed_tag_{e:.9g}']=base*(1-e)+F.one_hot(torch.tensor(tag,device=args.device),101)*e
  variants[f'uniform_{e:.9g}']=base*(1-e)+torch.ones_like(base)*(e/101)
 names={84:'P',56:'R2',179:'R4',475:'R5'};macros=training_macros();records=[];saved={'input':x,'calibration':cal,'template':template.cpu().numpy(),'prefix':prefix.cpu().numpy()}
 for token,name in names.items():
  target=apply_form(x,macros[name]);arithmetic=ex.execute(x,[token]);saved[f'{token}_target']=target
  for condition,state in variants.items():
   pred=torch.cat([ex.step(state[s:s+128],token).argmax(-1) for s in range(0,len(x),128)]).cpu().numpy()-1
   saved[f'{token}_{condition}']=pred
   records.append({'token':token,'task':name,'condition':condition,'accuracy':score(pred,target)['list_accuracy'],'arithmetic_agreement':score(pred,arithmetic)['list_accuracy'],'modal_preserved':float((state.argmax(-1)==base.argmax(-1)).all(-1).float().mean())})
 np.savez_compressed(args.output/'arrays.npz',**saved)
 write_json(args.output/'summary.json',{'calibration_seed':2026120306,'tag_value':tag-1,'calibrated_epsilon':eps,'template':template.cpu().tolist(),'records':records,'weights_unchanged':module_hash(ex.d)==ex.hash,'source_sha256':checksum(__file__)})
 shutil.copy(__file__,args.output/'executed_source.py');print(json.dumps({'tag':tag-1,'epsilon':eps,'records':records}),flush=True)
if __name__=='__main__':main()
