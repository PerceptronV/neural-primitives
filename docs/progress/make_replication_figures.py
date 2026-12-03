"""Two-seed macro-composition figures; full failures and conditional subsets stay separate."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from language_regularisation.analysis.figures import save_figure
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=HERE/'assets/figures';sources={}
for p in (HERE/'assets/fonts').glob('EBGaramond-*.ttf'):font_manager.fontManager.addfont(p)
plt.rcParams.update({'font.family':'EB Garamond','font.size':17,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def read(path):
 p=ROOT/path;sources[path]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
audit=read('docs/progress/semantic-replication-audit.json');assert audit['passed'] and audit['matched_composition_inputs_identical']
data=[dict(seed=0,**r) for r in audit['matched_original_composition']]+[dict(seed=1,**r) for r in audit['composition']]
fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
for ax,subset,title in zip(axes,[False,True],['All 23 task macros','21 individually competent macros']):
 for j,(mode,label,col) in enumerate([('soft','Soft states','#246685'),('boundary_hard','Hard between macros','#26836c'),('every_token_hard','Hard after every symbol','#b57a22')]):
  vals=[]
  for seed in [0,1]:
   rr=[r for r in data if r['seed']==seed and r['condition']==mode and (not subset or r['eligible'])];assert len(rr)==(441 if subset else 529)
   vals.append(100*sum(r['correct'] for r in rr)/sum(r['lists'] for r in rr))
  ax.bar(np.arange(2)+(j-1)*.23,vals,width=.22,color=col,label=label)
  if subset and mode in ['soft','every_token_hard']:
   for seed,value in enumerate(vals):ax.text(seed+(j-1)*.23,value+1.8,f'{value:.2f}',ha='center',fontsize=12)
 ax.set_xticks([0,1],['Original\nselected 63k','Independent\nfixed 63k']);ax.set_ylim(0,109);ax.set_ylabel('Exact output accuracy (%)');ax.set_title(title)
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,frameon=False,fontsize=13,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.015));fig.tight_layout(rect=(0,.12,1,1));save_figure(fig,OUT/'slide-nli-composition-replication',title='Two separately trained interpreters;Same128fresh IID inputs per ordered macro pair; H/T failures retained; oracle macro selection, not programme inference',data=data);fig.savefig(OUT/'slide-nli-composition-replication.png',dpi=180,bbox_inches='tight');plt.close(fig)
(HERE/'replication-figure-provenance.json').write_text(json.dumps(sources,indent=2)+'\n');print('Created independently audited two-seed composition figure')
