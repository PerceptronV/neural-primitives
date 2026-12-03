"""Full-denominator boundary-repair figures with independent NumPy scoring."""
import json
from pathlib import Path
import numpy as np
from primitive_semantics_nli import ROOT,training_macros,apply_form
from language_regularisation.analysis.figures import use_headless,save_figure
from language_regularisation.common.provenance import write_json
BASE=ROOT/'runs/primitive-semantics-new-macro-20261203-v1';OUT=ROOT/'runs/primitive-semantics-figures-20261203-v1';s=json.loads((BASE/'summary.json').read_text());arrays=np.load(BASE/'arrays.npz');macros=training_macros();macros['HT']=s['HT_form'];rows=[]
old=json.loads((ROOT/'runs/primitive-semantics-20261203-v1/summary.json').read_text());eligible=set(old['composition']['eligible_calibration95'])|{'HT'}
for r in s['rows']:
 x=arrays[f"input_{r['distribution']}"];target=apply_form(apply_form(x,macros[r['first']]),macros[r['second']]);prediction=arrays[f"{r['distribution']}_{r['first']}_{r['second']}_{r['condition']}"];correct=np.all(prediction==target,-1);assert float(correct.mean())==r['list_accuracy'];rows.append({**r,'correct':int(correct.sum()),'queries':len(x),'eligible':r['first'] in eligible and r['second'] in eligible})
aggregate=[]
for distribution in ['iid','binary','constants']:
 for condition in ['soft','boundary_hard','internal_HT_hard']:
  for subset in ['all','competent']:
   selected=[r for r in rows if r['distribution']==distribution and r['condition']==condition and (subset=='all' or r['eligible'])];n=sum(r['queries'] for r in selected);k=sum(r['correct'] for r in selected);aggregate.append({'cohort':'new_HT','distribution':distribution,'condition':condition,'subset':subset,'pairs':len(selected),'correct':k,'queries':n,'accuracy':k/n})
p=np.load(ROOT/'runs/primitive-semantics-20261203-v1/composition-predictions.npz');names=old['composition']['task_names'];mask=np.array([[a in eligible and b in eligible for b in names] for a in names])
for condition in ['soft','boundary_hard','every_token_hard']:
 correct=np.all(p[condition]==p['target'],-1)
 for subset in ['all','competent']:
  c=correct if subset=='all' else correct[mask];aggregate.append({'cohort':'original_training','distribution':'iid','condition':condition,'subset':subset,'pairs':529 if subset=='all' else 441,'correct':int(c.sum()),'queries':c.size,'accuracy':float(c.mean())})
plt=use_headless();fig,axes=plt.subplots(1,3,figsize=(13,4.5),sharey=True)
for ax,cohort,distribution,title in zip(axes,['original_training','new_HT','new_HT'],['iid','iid','binary'],['Original training macros / IID','New HT macro reuse / IID','New HT macro reuse / binary']):
 conditions=['soft','boundary_hard','every_token_hard' if cohort=='original_training' else 'internal_HT_hard']
 for j,subset in enumerate(['all','competent']):
  selected=[next(r for r in aggregate if r['cohort']==cohort and r['distribution']==distribution and r['condition']==c and r['subset']==subset) for c in conditions];values=[100*r['accuracy'] for r in selected];bars=ax.bar(np.arange(3)+(j-.5)*.35,values,.35,label=f"{subset}: {selected[0]['pairs']} pairs",color=['#97b3ce','#245b85'][j])
  for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,v+1,(f'{v:.2f}' if 99<v<100 else f'{v:.1f}'),ha='center',fontsize=8)
 ax.set_title(title);ax.set_xticks(range(3),['No projection','At macro\nboundary','Every token' if cohort=='original_training' else 'Inside HT\n(one projection)']);ax.set_ylim(0,111);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False,fontsize=8)
axes[0].set_ylabel('Exact-list accuracy (%)');save_figure(fig,OUT/'boundary-repair',title='Grounding the discovered HT macro repairs IID reuse; low-diversity failures remain',data=aggregate);fig.savefig(OUT/'boundary-repair.png',bbox_inches='tight',dpi=200);plt.close(fig)

pairs=list(dict.fromkeys((r['first'],r['second']) for r in rows));conditions=['soft','boundary_hard','internal_HT_hard'];matrix=np.array([[next(r['list_accuracy'] for r in rows if r['first']==a and r['second']==b and r['distribution']==d and r['condition']==c) for d in ['iid','binary'] for c in conditions] for a,b in pairs]);fig,ax=plt.subplots(figsize=(8,12));im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto');ax.set_yticks(range(len(pairs)),[f'{a} → {b}'+(' *' if a not in eligible or b not in eligible else '') for a,b in pairs],fontsize=7);ax.set_xticks(range(6),['IID soft','IID boundary','IID inside','Binary soft','Binary boundary','Binary inside'],rotation=30,ha='right');ax.grid(False);ax.axvline(2.5,color='white',lw=2);fig.colorbar(im,ax=ax,label='Exact-list accuracy');save_figure(fig,OUT/'boundary-all47',title='All47 ordered pairs retained; * contains a failed H/T training macro',data=rows);fig.savefig(OUT/'boundary-all47.png',bbox_inches='tight',dpi=180);plt.close(fig)
write_json(BASE/'independent-audit.json',{'all_saved_predictions_rescored':True,'aggregate':aggregate,'eligible_training_operations':sorted(eligible-{'HT'}),'competent_new_pairs':43,'all_new_pairs':47,'HT_HT_counted_once':True});print(json.dumps(aggregate))
