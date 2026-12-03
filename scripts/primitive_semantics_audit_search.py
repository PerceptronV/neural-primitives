"""Independent full-512 official-forward audit and retained inference comparisons."""
import argparse,json,time,shutil
from dataclasses import replace
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from primitive_semantics_nli import ROOT,DATA
from experiments.nli_paper_control.model import make_pair,set_temperatures
from experiments.nli_paper_control.data import checksum
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import write_json,module_hash
from language_regularisation.analysis.figures import save_figure,use_headless

FULL=ROOT/'runs/nli-4x512-gen01-int05-20261117-v1/training/best-id-diagnostic.pt'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
 torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
 base=ROOT/'runs/primitive-semantics-search-20261203-v1';compiled=ROOT/'runs/primitive-semantics-compile-20261203-v2'
 records=[json.loads(line) for p in [base/'records-0000.jsonl',base/'records-0024.jsonl'] for line in p.read_text().splitlines()];assert len(records)==1400;assert [r['ordinal'] for r in records]==list(range(1400))
 comp=[json.loads(line) for line in (compiled/'records.jsonl').read_text().splitlines()];assert len(comp)==1400
 historical=json.loads((ROOT/'runs/nli-best63k-gradient-search-20261117-v1/large/records.json').read_text());old={(r['partition'],r['index']):r for r in historical}
 data={p:{k:np.load(DATA/f'{p}.{k}.npy',mmap_mode='r') for k in ['x','y']} for p in ['test_id','test_ood']};data['independent']=dict(np.load(base/'independent-data.npz'))
 labels={p:np.load(DATA/f'{p}.evaluator.npy',mmap_mode='r') for p in ['test_id','test_ood']};labels['independent']=data['independent']['task_ids']
 functions=json.loads((DATA/'functions.evaluator.json').read_text())
 assert checksum(FULL)=='0966305ac1a1e1e1f6823b301a1a9dc182db94885eeace86eadd8f53b1cff4db'
 checkpoint=torch.load(FULL,map_location='cpu',weights_only=False);g,d=make_pair(SymbolicConfig(**checkpoint['model_config']),checkpoint['config']['annealing']);g.load_state_dict(checkpoint['producer']);d.load_state_dict(checkpoint['consumer']);set_temperatures(g,d,checkpoint['config']['annealing'],checkpoint['update']);g=g.to(args.device).eval();d=d.to(args.device).eval();d.config=replace(d.config,program_length=64);hashes=(module_hash(g),module_hash(d))
 flat=[];audit_errors=[]
 for row,c in zip(records,comp):
  assert row['ordinal']==c['ordinal'] and row['index']==c['index'] and row['partition']==c['partition']
  for cap in [4,8]:assert row['methods'][f'macro{cap}']['candidates']==row['methods'][f'random{cap}']['candidates']
  a=data[row['partition']];x=np.array(a['x'][row['index']]);y=np.array(a['y'][row['index']]);task=int(labels[row['partition']][row['index']])
  for method,item in list(row['methods'].items())+[(f'compiler_{k}',v) for k,v in c['methods'].items()]:
   pred=np.array(item['prediction']);correct=int(np.all(pred==y[3:],-1).sum());assert correct==item['correct']
   flat.append({'ordinal':row['ordinal'],'partition':row['partition'],'index':row['index'],'task_id':task,'depth':functions[task]['minimum_depth'],'method':method,'correct':correct,'queries':3,'code':item['code'],'seconds':item['seconds'],'candidates':item.get('candidates',item.get('symbolic_candidates')),'neural_candidates':item.get('neural_candidates',item.get('candidates')),'transition_examples':item.get('transition_examples'),'support_nll':item['support_nll'],'prediction':item['prediction']})
 # Audit every selected programme using the ORIGINAL full512 official consumer, not custom transitions/export.
 for start in range(0,len(flat),128):
  chunk=flat[start:start+128];width=max(1,max(len(r['code']) for r in chunk));ids=np.zeros((len(chunk),width),np.int64);xs=[];ys=[]
  for i,r in enumerate(chunk):
   ids[i,:len(r['code'])]=r['code'];a=data[r['partition']];xs.append(np.array(a['x'][r['index']]));ys.append(np.array(a['y'][r['index']]))
  values=F.one_hot(torch.tensor(ids,device=args.device),512).float().repeat_interleave(6,0);program=Program(values,torch.ones(values.shape[:2],device=args.device,dtype=torch.bool),'relaxed')
  x=torch.tensor(np.array(xs),device=args.device).long()+1;y=torch.tensor(np.array(ys),device=args.device).long()+1
  logp=d(x.flatten(0,1),program).reshape(len(chunk),6,20,101);pred=logp[:,3:].argmax(-1).cpu().numpy()-1
  losses=-logp[:,:3].gather(-1,y[:,:3,...,None]).mean((1,2,3)).cpu().numpy()
  for i,r in enumerate(chunk):
   if not np.array_equal(pred[i],r['prediction']):audit_errors.append({'ordinal':r['ordinal'],'method':r['method'],'issue':'query_prediction'})
   if abs(float(losses[i])-r['support_nll'])>2e-4:audit_errors.append({'ordinal':r['ordinal'],'method':r['method'],'issue':'support_nll','saved':r['support_nll'],'official':float(losses[i])})
 # Direct original G hard-program predictions on the identical1400 tasks.
 for start in range(0,len(records),128):
  chunk=records[start:start+128];xs=np.array([data[r['partition']]['x'][r['index']] for r in chunk]);ys=np.array([data[r['partition']]['y'][r['index']] for r in chunk]);x=torch.tensor(xs,device=args.device).long()+1;y=torch.tensor(ys,device=args.device).long()+1
  values=g(x[:,:3],y[:,:3]).values;codes=values.argmax(-1);v=F.one_hot(codes,512).float().repeat_interleave(3,0);program=Program(v,torch.ones(v.shape[:2],device=args.device,dtype=torch.bool),'relaxed');pred=d(x[:,3:].flatten(0,1),program).argmax(-1).reshape(len(chunk),3,20);correct=(pred==y[:,3:]).all(-1).sum(-1).cpu().numpy()
  for i,r in enumerate(chunk):
   task=int(labels[r['partition']][r['index']]);flat.append({'ordinal':r['ordinal'],'partition':r['partition'],'index':r['index'],'task_id':task,'depth':functions[task]['minimum_depth'],'method':'direct_hard','correct':int(correct[i]),'queries':3,'code':codes[i].cpu().tolist(),'seconds':None,'candidates':1,'neural_candidates':1,'transition_examples':12,'support_nll':None,'prediction':(pred[i].cpu().numpy()-1).tolist()})
 for r in records:
  key=(r['partition'],r['index'])
  if key not in old:continue
  source=old[key];task=int(labels[r['partition']][r['index']])
  for method,name in [('gradient_soft','search'),('gradient_hard','hard_search')]:flat.append({'ordinal':r['ordinal'],'partition':r['partition'],'index':r['index'],'task_id':task,'depth':functions[task]['minimum_depth'],'method':method,'correct':source['scores'][name]['correct'],'queries':3,'code':None,'seconds':source['search_seconds'],'candidates':8192,'neural_candidates':8192*101,'transition_examples':None,'support_nll':None,'prediction':None})
 assert hashes==(module_hash(g),module_hash(d));write_json(args.output/'audit.json',{'official_full512_programmes_audited':11200,'audit_errors':audit_errors,'weights_unchanged':True,'checkpoint_sha256':checksum(FULL),'source_sha256':checksum(__file__),'records':1400,'query_targets_used_for_selection':0,'query_selection_statement':'Verified by source inspection; saved candidate pools contain only support NLLs.'});assert not audit_errors,audit_errors[:5]
 write_json(args.output/'records.json',flat)
 # Episode bootstrap intervals; function-cluster intervals also retained.
 rng=np.random.default_rng(2026120312);summary=[]
 for partition in ['test_ood','test_id','independent']:
  for method in sorted(set(r['method'] for r in flat if r['partition']==partition)):
   selected=[r for r in flat if r['partition']==partition and r['method']==method];values=np.array([r['correct']/3 for r in selected]);bootstrap=values[rng.integers(0,len(values),(2000,len(values)))].mean(-1)
   tasks=np.array([r['task_id'] for r in selected]);groups=np.unique(tasks);sums=np.array([values[tasks==t].sum() for t in groups]);counts=np.array([(tasks==t).sum() for t in groups]);ix=rng.integers(0,len(groups),(2000,len(groups)));cluster=sums[ix].sum(-1)/counts[ix].sum(-1)
   times=[r['seconds'] for r in selected if r['seconds'] is not None];summary.append({'partition':partition,'method':method,'correct':int(sum(r['correct'] for r in selected)),'queries':3*len(selected),'episodes':len(selected),'functions':len(groups),'accuracy':float(values.mean()),'episode_ci_low':float(np.quantile(bootstrap,.025)),'episode_ci_high':float(np.quantile(bootstrap,.975)),'function_ci_low':float(np.quantile(cluster,.025)),'function_ci_high':float(np.quantile(cluster,.975)),'mean_seconds':float(np.mean(times)) if times else None,'mean_candidates':float(np.mean([r['candidates'] for r in selected]))})
 write_json(args.output/'summary.json',{'rows':summary,'independent_depth_counts':{str(d):sum(r['depth']==d and r['method']=='direct_hard' and r['partition']=='independent' for r in flat) for d in [2,3,4]},'historical_depth_counts':{str(d):sum(r['depth']==d and r['method']=='direct_hard' and r['partition']=='test_ood' for r in flat) for d in [2,3,4]},'interpretation':'Historical and independent functions have different depth distributions. Compiler is a family-specific symbolic-inductive-bias control. Gradient comparisons are not compute matched.'})
 plt=use_headless();order=['direct_hard','gradient_soft','gradient_hard','raw4','macro4','random4','macro8','random8','compiler_raw4','compiler_macro4','compiler_macro8']
 fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True)
 for ax,partition,title in zip(axes,['test_ood','independent'],['Historical OOD:1,000 tasks','New function IDs:200 tasks']):
  for i,name in enumerate(order):
   found=[r for r in summary if r['partition']==partition and r['method']==name]
   if not found:continue
   r=found[0];colour='tab:green' if name.startswith('compiler') else ('tab:orange' if name.endswith('8') else 'tab:blue');v=100*r['accuracy'];ax.barh(i,v,color=colour);ax.errorbar(v,i,xerr=[[v-100*r['episode_ci_low']],[100*r['episode_ci_high']-v]],color='black',capsize=2);ax.text(v+1,i,f'{v:.1f}%',va='center',fontsize=8)
  ax.set_title(title);ax.set_xlabel('Exact-query accuracy (%)');ax.set_xlim(0,65);ax.set_yticks(range(len(order)),[x.replace('_',' ') for x in order]);ax.grid(axis='y',visible=False)
 axes[0].invert_yaxis();save_figure(fig,args.output/'inference-comparison',title='Frozen learned macros support OOD execution; search and task-family bias matter',data=summary);fig.savefig(args.output/'inference-comparison.png',bbox_inches='tight',dpi=200);plt.close(fig)
 shutil.copy(__file__,args.output/'executed_source.py');print(json.dumps(summary))
if __name__=='__main__':main()
