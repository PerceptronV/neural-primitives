"""Comparison that makes the sufficient algebraic inductive-bias control explicit."""
import json
from pathlib import Path
import numpy as np
from primitive_semantics_nli import ROOT
from language_regularisation.analysis.figures import save_figure,use_headless
from language_regularisation.common.provenance import write_json
base=ROOT/'runs/primitive-semantics-search-audit-20261203-v2';out=ROOT/'runs/primitive-semantics-figures-20261203-v1';summary=json.loads((base/'summary.json').read_text());rows=summary['rows'];family=json.loads((ROOT/'runs/primitive-semantics-family-control-20261203-v1/summary.json').read_text())['rows'];expanded=[json.loads(s) for s in (ROOT/'runs/primitive-semantics-expand-20261203-v1/records.jsonl').read_text().splitlines()]
for r in family:
 rows.append({'partition':r['partition'],'method':'family_only_noNN','correct':r['correct'],'queries':r['queries'],'episodes':r['queries']//3,'functions':None,'accuracy':r['correct']/r['queries'],'episode_ci_low':1.,'episode_ci_high':1.,'function_ci_low':1.,'function_ci_high':1.,'mean_seconds':None,'mean_candidates':None})
for partition in ['test_ood','test_id','independent']:
 selected=[r for r in expanded if r['partition']==partition]
 for policy in ['soft','boundary']:
  k=sum(r['methods'][policy]['correct'] for r in selected);rows.append({'partition':partition,'method':f'expanded4_{policy}','correct':k,'queries':3*len(selected),'episodes':len(selected),'functions':None,'accuracy':k/(3*len(selected)),'episode_ci_low':None,'episode_ci_high':None,'function_ci_low':None,'function_ci_high':None,'mean_seconds':float(np.mean([r['methods'][policy]['seconds'] for r in selected])),'mean_candidates':2092})
order=['direct_hard','gradient_soft','gradient_hard','raw4','macro4','random4','macro8','random8','compiler_raw4','compiler_macro4','compiler_macro8','expanded4_soft','expanded4_boundary','family_only_noNN'];plt=use_headless();fig,axes=plt.subplots(1,2,figsize=(13,7.5),sharey=True)
labels={'compiler_raw4':'Raw-symbol family compiler (4 tokens)','compiler_macro4':'Training-macro family compiler (4 tokens)','compiler_macro8':'Training-macro family compiler (8 tokens)','family_only_noNN':'Known-family solver (no neural model)','expanded4_soft':'Discovered-pair compiler, soft (4 tokens)','expanded4_boundary':'Discovered-pair compiler, boundary (4 tokens)','direct_hard':'Direct hard programme','gradient_soft':'Gradient search, soft programme','gradient_hard':'Gradient search, then argmax','raw4':'Raw-token beam (4 tokens)','macro4':'Macro beam (4 tokens)','random4':'Matched random phrases (4 tokens)','macro8':'Macro beam (8 tokens)','random8':'Matched random phrases (8 tokens)'}
for ax,partition,title in zip(axes,['test_ood','independent'],['Historical OOD:1,000 tasks','Unseen function IDs:200 tasks (86.5% depth4)']):
 for i,name in enumerate(order):
  selected=[r for r in rows if r['partition']==partition and r['method']==name]
  if not selected:
   ax.text(1,i,'not evaluated',va='center',fontsize=8,color='grey');continue
  r=selected[0];colour='#666666' if name=='family_only_noNN' else ('#26836c' if 'compiler' in name or 'expanded' in name else '#397aa6');v=100*r['accuracy'];ax.barh(i,v,color=colour)
  if r['episode_ci_low'] is not None:ax.errorbar(v,i,xerr=[[v-100*r['episode_ci_low']],[100*r['episode_ci_high']-v]],color='black',capsize=2)
  ax.text(max(v,100*r['episode_ci_high'] if r['episode_ci_high'] is not None else v)+1,i,f'{v:.1f}%',va='center',fontsize=8)
 ax.set_title(title);ax.set_xlim(0,110);ax.set_yticks(range(len(order)),[labels[k] for k in order],fontsize=8);ax.set_xlabel('Exact-query accuracy (%)');ax.grid(axis='y',visible=False);ax.axhline(7.5,color='grey',ls=':',lw=1)
axes[0].invert_yaxis();save_figure(fig,out/'comparison-with-family-control',title='The explicit algebraic family solves this benchmark; compilers diagnose learned-library reachability',data=rows);fig.savefig(out/'comparison-with-family-control.png',bbox_inches='tight',dpi=200);plt.close(fig)
# Paired function-cluster bootstrap comparisons for the generic searches.
flat=json.loads((base/'records.json').read_text());rng=np.random.default_rng(2026120318);comparisons=[]
for partition in ['test_ood','independent']:
 for first,second in [('macro4','random4'),('macro8','random8'),('macro4','raw4')]:
  a={r['ordinal']:r for r in flat if r['partition']==partition and r['method']==first};b={r['ordinal']:r for r in flat if r['partition']==partition and r['method']==second};assert a.keys()==b.keys();ids=sorted(a);d=np.array([(a[i]['correct']-b[i]['correct'])/3 for i in ids]);tasks=np.array([a[i]['task_id'] for i in ids]);groups=np.unique(tasks);sums=np.array([d[tasks==t].sum() for t in groups]);counts=np.array([(tasks==t).sum() for t in groups]);ix=rng.integers(0,len(groups),(5000,len(groups)));boot=sums[ix].sum(-1)/counts[ix].sum(-1);comparisons.append({'partition':partition,'first':first,'second':second,'paired_difference':float(d.mean()),'function_cluster_ci_low':float(np.quantile(boot,.025)),'function_cluster_ci_high':float(np.quantile(boot,.975)),'bootstrap_seed':2026120318,'scope':'Task/function uncertainty conditional on one trained model and one random-search seed per task; not cross-training-seed uncertainty.'})
write_json(out/'paired-search-comparisons.json',comparisons)
