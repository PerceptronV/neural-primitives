"""Task-family-specific abstraction control: fit and compose permutation+offset macros."""
import argparse,json,time,shutil
from pathlib import Path
import numpy as np,torch
from primitive_semantics_nli import Executor,ROOT,DATA,normal_form,apply_form
from primitive_semantics_search import library,score_programmes,SELECTION
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

IDENTITY=(tuple(range(20)),0)
def compose(a,b):
 p,k=a;q,j=b;return (tuple(p[i] for i in q),(k+j)%100)

def compile_library(forms,cap,max_depth=4):
 current={IDENTITY:((),())};all_seen=dict(current)
 for depth in range(max_depth):
  nxt={}
  for f,(code,path) in current.items():
   for i,(g,macro) in enumerate(forms):
    c=code+macro
    if len(c)>cap:continue
    key=compose(f,g);candidate=(c,path+(i,))
    if key not in nxt or (len(c),c)<(len(nxt[key][0]),nxt[key][0]):nxt[key]=candidate
  for key,candidate in nxt.items():
   if key not in all_seen or (len(candidate[0]),candidate[0])<(len(all_seen[key][0]),all_seen[key][0]):all_seen[key]=candidate
  current=nxt
 return all_seen

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
 torch.set_num_threads(2);torch.set_grad_enabled(False);ex=Executor(args.device);rng=np.random.default_rng(2026120309);cal=rng.integers(0,100,(256,20));check=rng.integers(0,100,(1024,20))
 phrases=[c for c in library() if c];families={'macro':phrases,'raw':[(t,) for t in ex.original_ids if t]};fits={};libraries={}
 for family,codes in families.items():
  forms=[];rows=[]
  for code in codes:
   pred=ex.execute(cal,code);f=normal_form(cal,pred);key=(tuple(f['permutation']),f['offset']);forms.append((key,code));actual=ex.execute(check,code);expected=apply_form(check,f)
   rows.append({'code':code,'fit':f,'heldout_exact':float(np.all(actual==expected,-1).mean()),'heldout_token':float((actual==expected).mean())})
  fits[family]=rows
  for cap in ([4,8] if family=='macro' else [4]):
   compiled=compile_library(forms,cap);libraries[f'{family}{cap}']=compiled
   write_json(args.output/f'library-{family}{cap}.json',[{'permutation':k[0],'offset':k[1],'code':v[0],'path':v[1]} for k,v in compiled.items()])
 write_json(args.output/'request.json',{'seed':2026120309,'fit_examples':256,'heldout_probes':1024,'family':'Global mod100 offset and bijective permutation; explicit task-family inductive bias, not generic learned grammar','selection':'Enumerate macro compositions; retain up to8 smallest support Hamming-distance candidates; choose by frozen-neural support NLL; query unseen','fits':fits,'compiled_counts':{k:len(v) for k,v in libraries.items()},'source_sha256':checksum(__file__)})
 source=ROOT/'runs/primitive-semantics-search-20261203-v1';r=json.loads((source/'request.json').read_text());records=r['historical']+[{'index':i,'partition':'independent','seed':2026120400+i} for i in range(200)]
 arrays={p:{k:np.load(DATA/f'{p}.{k}.npy',mmap_mode='r') for k in ['x','y']} for p in ['test_id','test_ood']};arrays['independent']=dict(np.load(source/'independent-data.npz'))
 cached={name:(np.array([k[0] for k in lib]),np.array([k[1] for k in lib]),list(lib.values())) for name,lib in libraries.items()}
 for ordinal,row in enumerate(records):
  a=arrays[row['partition']];x=np.array(a['x'][row['index']]);y=np.array(a['y'][row['index']]);result={'ordinal':ordinal,**row,'methods':{}}
  for name,(perms,offsets,codes) in cached.items():
   start=time.perf_counter();pred=(x[:3][:,perms]+offsets[None,:,None])%100
   distances=(pred!=y[:3,None,:]).sum((0,2));top=np.argsort(distances,kind='stable')[:8];programmes=[codes[i][0] for i in top];scores=score_programmes(ex,x[:3],y[:3],programmes);best=int(scores.argmin());chosen=int(top[best]);code=codes[chosen][0];query=ex.execute(x[3:],code)
   result['methods'][name]={'code':code,'path':codes[chosen][1],'support_nll':float(scores[best]),'symbolic_support_errors':int(distances[chosen]),'symbolic_exact_candidates':int((distances==0).sum()),'neural_candidates':len(top),'symbolic_candidates':len(perms),'correct':int(np.all(query==y[3:],-1).sum()),'queries':3,'prediction':query.tolist(),'seconds':time.perf_counter()-start}
  with (args.output/'records.jsonl').open('a') as stream:stream.write(json.dumps(result)+'\n')
  if ordinal%100==0:print(ordinal,{k:v['correct'] for k,v in result['methods'].items()},flush=True)
 write_json(args.output/'verification.json',{'weights_unchanged':module_hash(ex.d)==ex.hash,'records':len(records)});shutil.copy(__file__,args.output/'executed_source.py')
if __name__=='__main__':main()
