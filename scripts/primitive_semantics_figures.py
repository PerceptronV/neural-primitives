"""Audited scientific figures for frozen NLI primitive semantics."""
import json
from pathlib import Path
import numpy as np
from language_regularisation.analysis.figures import save_figure,use_headless
from language_regularisation.common.provenance import write_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'runs/primitive-semantics-20261203-v1';FLAG=ROOT/'runs/primitive-semantics-flag-20261203-v1';OUT=ROOT/'runs/primitive-semantics-figures-20261203-v1'
OUT.mkdir(exist_ok=True);plt=use_headless()
s=json.loads((BASE/'summary.json').read_text());p=np.load(BASE/'composition-predictions.npz');names=s['composition']['task_names'];eligible=s['composition']['eligible_calibration95'];ix=[names.index(n) for n in eligible]
rows=[]
for mode in ['soft','boundary_hard','every_token_hard']:
 correct=np.all(p[mode]==p['target'],axis=-1);means=correct.mean(-1)
 for i,a in enumerate(names):
  for j,b in enumerate(names):
   row={'mode':mode,'first':a,'second':b,'eligible':a in eligible and b in eligible,'correct':int(correct[i,j].sum()),'queries':128,'accuracy':float(means[i,j])};rows.append(row)
   original=next(r for r in s['composition']['rows'] if r['first']==a and r['second']==b)
   assert row['accuracy']==original[mode]
fig,axes=plt.subplots(1,3,figsize=(12,4),sharex=True,sharey=True)
for ax,mode,title in zip(axes,['soft','boundary_hard','every_token_hard'],['Soft intermediate states','Hard macro boundaries','Hard every token']):
 acc=np.all(p[mode]==p['target'],axis=-1).mean(-1);im=ax.imshow(acc,vmin=0,vmax=1,cmap='viridis');ax.set_title(title)
 ax.set_xticks(range(len(names)),names,rotation=90,fontsize=7);ax.set_yticks(range(len(names)),names,fontsize=7);ax.set_xlabel('Second training macro');ax.grid(False)
axes[0].set_ylabel('First training macro');fig.colorbar(im,ax=axes,fraction=.025,pad=.02,label='Exact-list accuracy')
save_figure(fig,OUT/'composition',title='The learned macros compose; internal hardening destroys the mode prefix',data=rows);fig.savefig(OUT/'composition.png',bbox_inches='tight',dpi=200);plt.close(fig)

a=json.loads((FLAG/'summary.json').read_text());df=a['records'];eps=a['calibrated_epsilon'];conditions=['native','hard',f'fixed_tag_{eps:.9g}',f'uniform_{eps:.9g}','tail_value_shuffle'];labels=['Native prefix','Argmax state','Synthetic value-3 flag','Uniform, same mass','Shuffled tail values'];fig,ax=plt.subplots(figsize=(9,4));width=.16
for i,condition in enumerate(conditions):
 v=np.array([next(r['accuracy'] for r in df if r['condition']==condition and r['task']==n) for n in ['P','R2','R4','R5']])*100;ax.bar(np.arange(4)+(i-2)*width,v,width,label=labels[i])
ax.set_xticks(range(4),['Pair swap','Rotate 2','Rotate 4','Rotate 5']);ax.set_ylabel('Intended permutation accuracy (%)');ax.set_ylim(0,110);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3,frameon=False)
save_figure(fig,OUT/'causal-flag',title='Less than 0.7% probability mass switches a hard symbol’s operation',data=[r for r in df if r['condition'] in conditions]);fig.savefig(OUT/'causal-flag.png',bbox_inches='tight',dpi=200);plt.close(fig)

r=[]
for row in df:
 if row['token']!=84:continue
 for name in ['fixed_tag_','uniform_']:
  if row['condition'].startswith(name) and row['condition']!='fixed_tag_native_mass':r.append({'condition':name[:-1],'epsilon':float(row['condition'][len(name):]),'permutation_accuracy':row['accuracy'],'increment_accuracy':row['arithmetic_agreement']})
dose=r;fig,ax=plt.subplots(figsize=(7,4))
for kind,color in [('fixed_tag','tab:blue'),('uniform','tab:orange')]:
 part=sorted([r for r in dose if r['condition']==kind and r['epsilon']>0],key=lambda r:r['epsilon'])
 ax.plot([r['epsilon'] for r in part],[100*r['permutation_accuracy'] for r in part],'o-',color=color,label=kind.replace('_',' ')+' → pair swap')
 ax.plot([r['epsilon'] for r in part],[100*r['increment_accuracy'] for r in part],'--',color=color,alpha=.6,label=kind.replace('_',' ')+' → increment2')
ax.axvline(eps,color='black',ls=':',label='Calibration mean tail mass');ax.set_xscale('log');ax.set_xlabel('Injected probability mass ε');ax.set_ylabel('Exact-list accuracy (%)');ax.set_ylim(-2,105);ax.legend(fontsize=8)
save_figure(fig,OUT/'flag-dose',title='The mode switch depends on the tail’s value, not just softness',data=dose);fig.savefig(OUT/'flag-dose.png',bbox_inches='tight',dpi=200);plt.close(fig)

probe=[]
for name,item in s['macros'].items():
 for distribution,metrics in item['scores'].items():probe.append({'macro':name,'distribution':distribution,**metrics['task']})
dfprobe=probe;order=['iid','sorted','ramps','constants','single_coordinate','binary'];mat=np.array([[next(r['list_accuracy'] for r in probe if r['macro']==n and r['distribution']==d) for d in order] for n in names])
fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(mat,vmin=0,vmax=1,cmap='viridis',aspect='auto');ax.set_yticks(range(len(names)),names,fontsize=8);ax.set_xticks(range(len(order)),['Uniform IID','Sorted','Ramps','Constants','Single-coordinate','Binary {0,99}'],rotation=25,ha='right');ax.grid(False);fig.colorbar(im,ax=ax,label='Exact-list accuracy');save_figure(fig,OUT/'input-shift',title='Uniform-input compositionality does not imply robust arithmetic',data=dfprobe);fig.savefig(OUT/'input-shift.png',bbox_inches='tight',dpi=200);plt.close(fig)

summary={}
for mode in ['soft','boundary_hard','every_token_hard']:
 c=np.all(p[mode]==p['target'],axis=-1);sub=c[ix][:,ix];summary[mode]={'all_correct':int(c.sum()),'all_queries':c.size,'competent_correct':int(sub.sum()),'competent_queries':sub.size,'competent_accuracy':float(sub.mean())}
write_json(OUT/'audit.json',{'independent_numpy_composition_readback':summary,'soft_boundary_predictions_identical':bool(np.array_equal(p['soft'],p['boundary_hard'])),'figures':list(str(p.relative_to(ROOT)) for p in OUT.glob('*.pdf'))});print(summary)
