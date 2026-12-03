"""Figures for causal specificity, diversity controls and abstraction fidelity."""
import json
from pathlib import Path
import numpy as np
from language_regularisation.analysis.figures import save_figure,use_headless
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/primitive-semantics-figures-20261203-v1';plt=use_headless()
a=json.loads((ROOT/'runs/primitive-semantics-diversity-20261203-v1/summary.json').read_text());rows=a['records'];fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
for name in ['I1','I2','I5','P','V']:
 r=[r for r in rows if r['macro']==name and r['distinct_values']!='iid'];xs=[int(v['distinct_values']) for v in r]
 for ax,metric in zip(axes,['list_accuracy','token_accuracy']):ax.plot(xs,[100*v[metric] for v in r],'o-',label=name)
for ax,title in zip(axes,['Exact-list accuracy','Position accuracy']):ax.set_title(title);ax.set_xlabel('Distinct integer values per20-position input');ax.set_xticks([1,2,4,8,16,20]);ax.set_ylim(0,104)
axes[0].set_ylabel('Accuracy (%)');axes[1].legend(title='Training operation');save_figure(fig,OUT/'diversity-control',title='Reduced input diversity breaks execution despite uniform value marginals',data=rows);fig.savefig(OUT/'diversity-control.png',bbox_inches='tight',dpi=200);plt.close(fig)

b=json.loads((ROOT/'runs/primitive-semantics-automaton-20261203-v1/summary.json').read_text());rows=b['rows'];fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax,metric,title in zip(axes,['all_exact_agreement','covered_exact_agreement'],['All sampled programmes','Calibration-covered programmes (74.6%)']):
 for j,kind in enumerate(['one_mode','two_mode']):
  values=[next(r[metric] for r in rows if r['distribution']==d and r['surrogate']==kind)*100 for d in ['iid','binary','constants']];ax.bar(np.arange(3)+(j-.5)*.35,values,.35,label=kind.replace('_',' '))
 ax.set_title(title);ax.set_xticks(range(3),['Uniform IID','Binary {0,99}','Constants']);ax.set_ylim(0,105);ax.legend()
axes[0].set_ylabel('Agreement with neural execution (%)');save_figure(fig,OUT/'two-mode-fidelity',title='One control flag explains most IID execution, not a universally closed language',data=rows);fig.savefig(OUT/'two-mode-fidelity.png',bbox_inches='tight',dpi=200);plt.close(fig)

c=json.loads((ROOT/'runs/primitive-semantics-tag-controls-20261203-v1/summary.json').read_text());rows=[r for r in c['records'] if r['distribution']=='iid' and r['condition'].startswith('tag_')];fig,ax=plt.subplots(figsize=(10,3.5))
for token in [84,56,179,475]:
 r=[r for r in rows if r['token']==token];ax.plot([int(v['condition'][4:]) for v in r],[100*v['list_accuracy'] for v in r],'.-',alpha=.7,label=f'Suffix {token}')
ax.set_xlabel('Injected integer value (−1 denotes padding category)');ax.set_ylabel('Intended permutation accuracy (%)');ax.legend(ncol=4);ax.set_ylim(-2,105);save_figure(fig,OUT/'all-tag-controls',title='Integer value3 uniquely yields reliable mode switching on fresh IID inputs',data=rows);fig.savefig(OUT/'all-tag-controls.png',bbox_inches='tight',dpi=200);plt.close(fig)
