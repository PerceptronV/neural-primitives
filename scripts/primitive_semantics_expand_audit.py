"""Independent original-consumer audit of the posthoc phrase-boundary search."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from primitive_semantics_replication import FullExecutor
from primitive_semantics_nli import ROOT,DATA
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cpu');args=ap.parse_args();torch.set_num_threads(4);torch.set_grad_enabled(False);out=ROOT/'runs/primitive-semantics-expand-20261203-v1';records=[json.loads(s) for s in (out/'records.jsonl').read_text().splitlines()];assert len(records)==1400
 ex=FullExecutor(ROOT/'runs/nli-4x512-gen01-int05-20261117-v1/training/best-id-diagnostic.pt',args.device);base=ROOT/'runs/primitive-semantics-search-20261203-v1';data={p:{k:np.load(DATA/f'{p}.{k}.npy',mmap_mode='r') for k in ['x','y']} for p in ['test_id','test_ood']};data['independent']=dict(np.load(base/'independent-data.npz'));errors=[];maxnll=0
 def official(x,codes):
  width=max(1,max(map(len,codes)));ids=np.zeros((len(codes),width),np.int64)
  for i,c in enumerate(codes):ids[i,:len(c)]=c
  values=F.one_hot(torch.tensor(ids,device=ex.device),512).float().repeat_interleave(6,0);p=Program(values,torch.ones(values.shape[:2],device=ex.device,dtype=torch.bool),'relaxed');return ex.d(x.flatten(0,1),p).reshape(len(codes),6,20,101)
 for start in range(0,len(records),32):
  chunk=records[start:start+32];x=torch.tensor(np.array([data[r['partition']]['x'][r['index']] for r in chunk]),device=ex.device).long()+1;y=torch.tensor(np.array([data[r['partition']]['y'][r['index']] for r in chunk]),device=ex.device).long()+1
  for policy in ['soft','boundary']:
   if policy=='soft':logp=official(x,[r['methods'][policy]['code'] for r in chunk])
   else:
    state=x.clone();logp=F.one_hot(x,101).float().clamp_min(1e-9).log();paths=[r['methods'][policy]['path'] for r in chunk]
    for j in range(max(map(len,paths))):
     active=[i for i,p in enumerate(paths) if j<len(p)];partial=official(state[active],[paths[i][j] for i in active]);state[active]=partial.argmax(-1);logp[active]=partial
   pred=logp[:,3:].argmax(-1).cpu().numpy()-1;loss=-logp[:,:3].gather(-1,y[:,:3,...,None]).mean((1,2,3)).cpu().numpy()
   for i,r in enumerate(chunk):
    saved=r['methods'][policy];delta=abs(float(loss[i])-saved['support_nll']);maxnll=max(maxnll,delta)
    if not np.array_equal(pred[i],saved['prediction']):errors.append({'ordinal':r['ordinal'],'policy':policy,'issue':'prediction','differing_positions':int((pred[i]!=saved['prediction']).sum())})
    if delta>2e-4:errors.append({'ordinal':r['ordinal'],'policy':policy,'issue':'nll','error':delta})
    target=np.array(data[r['partition']]['y'][r['index']])[3:];assert int(np.all(np.array(saved['prediction'])==target,-1).sum())==saved['correct']
 write_json(out/'official-audit.json',{'device':args.device,'programmes':2800,'records':1400,'errors':errors,'max_support_nll_difference':maxnll,'weights_unchanged':module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash,'source_sha256':checksum(__file__),'implementation':'Original512 consumer. Soft programmes executed whole; boundary policies execute each complete phrase through official consumer then reinitialise next phrase from argmax integer output.'});shutil.copy(__file__,out/'official-audit-source.py');print(json.dumps({'errors':errors,'max_support_nll_difference':maxnll}))
if __name__=='__main__':main()
