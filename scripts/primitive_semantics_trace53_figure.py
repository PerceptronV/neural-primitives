"""Readable figure-only rendering of the retained53-trace causal audit."""
import json
from pathlib import Path
import numpy as np
from language_regularisation.analysis.figures import save_figure,use_headless
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/primitive-semantics-trace53-20261203-v1';s=json.loads((OUT/'summary.json').read_text());rows=s['rows'];plt=use_headless();fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
conditions=['native','argmax_state','tail_shape_donor','uniform_tail_same_mass','zero_skip_fixed_control','synthetic_skip_data','hard_program'];labels=['Original\nstate','Argmax\nstate','Donor\nprobability tail','Uniform tail\n(same mass)','Skip gate0\n(control fixed)','Synthetic\nskip-data state','Argmax\nprogramme']
for ax,distribution,title in zip(axes,['iid','exclude53'],['Uniform IID inputs','Inputs excluding53']):
 for j,key in enumerate(['recipient_accuracy','donor_accuracy']):
  values=[next(r[key] for r in rows if r['distribution']==distribution and r['condition']==c)*100 for c in conditions];ax.bar(np.arange(len(values))+(j-.5)*.35,values,.35,label=key.replace('_accuracy',' output'))
 ax.set_title(title);ax.set_xticks(range(len(conditions)),labels,fontsize=8);ax.set_ylim(0,105)
axes[0].set_ylabel('Exact rotated-list agreement (%)');handles,names=axes[0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',bbox_to_anchor=(.5,-.12),ncol=2,frameon=False)
save_figure(fig,OUT/'tail-data',title='The original53trace stores query data in a skip-gated probability tail',data=rows);fig.savefig(OUT/'tail-data.png',bbox_inches='tight',dpi=200);plt.close(fig)
