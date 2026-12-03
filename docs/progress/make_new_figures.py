"""Readable slide variants of completed scientific figures; retain plotted CSVs."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from language_regularisation.analysis.figures import save_figure
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=HERE/'assets/figures'
for p in (HERE/'assets/fonts').glob('EBGaramond-*.ttf'):font_manager.fontManager.addfont(p)
plt.rcParams.update({'font.family':'EB Garamond','font.size':17,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'stix'})
provenance={}
def read(path):
 p=ROOT/path;provenance[path]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def save(fig,name,data,title):
 save_figure(fig,OUT/name,title=title,data=data);fig.savefig(OUT/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
s=read('runs/primitive-semantics-flag-20261203-v1/summary.json');eps=s['calibrated_epsilon']
conditions=['native','hard',f'fixed_tag_{eps:.9g}',f'uniform_{eps:.9g}','tail_value_shuffle'];labels=['Native\nprefix','Hard\nstate','Fixed\nvalue-3 tag','Uniform\nsoftening','Shuffled\ntail values']
fig,ax=plt.subplots(figsize=(9,3.8));rows=[]
for i,cond in enumerate(conditions):
 rr=[r for r in s['records'] if r['condition']==cond];vals=[100*r['accuracy'] for r in rr]
 ax.bar(i,np.mean(vals),.55,color=['#246685','#aaa','#b57a22','#aaa','#aaa'][i]);ax.scatter(i+np.linspace(-.15,.15,4),vals,c='black',s=20,zorder=3)
 ax.text(i,np.mean(vals)+3,f'{np.mean(vals):.2f}%',ha='center',fontsize=16)
 rows.extend({'condition':cond,'suffix':r['token'],'accuracy_percent':100*r['accuracy']} for r in rr)
ax.set_xticks(range(5),labels);ax.set_ylim(-2,112);ax.set_ylabel('Intended permutation correct (%)');fig.tight_layout();save(fig,'slide-flag',rows,'Four suffixes; each dot is one suffix evaluated on1,024fresh lists')
path='runs/meta-structure-frozen-20261203-v1/edit-transfer.csv';p=ROOT/path;provenance[path]=hashlib.sha256(p.read_bytes()).hexdigest()
with p.open() as f:rows=list(csv.DictReader(f))
fig,ax=plt.subplots(figsize=(9,3.8));out=[]
for i,(kind,label,col) in enumerate([('overwrite_exact','Fixed overwrite','#888888'),('symbol_lookup','Per-slot symbol map','#246685'),('ridge_linear','Cross-slot linear map','#b57a22')]):
 vals=[]
 for j,condition in enumerate(['original','meta32','meta128']):
  rr=[r for r in rows if r['condition']==condition and r['family']==kind];yy=[float(r['accuracy_percent']) for r in rr];vals.append(np.mean(yy));ax.scatter(j+(i-1)*.08+np.linspace(-.025,.025,5),yy,s=17,color=col,alpha=.4)
  out.extend({'condition':condition,'family':kind,'seed':r['seed'],'accuracy_percent':float(r['accuracy_percent']),'null_percent':float(r['null_percent'])} for r in rr)
 ax.plot(range(3),vals,'o-',label=label,color=col,lw=2)
ax.set_xticks(range(3),['Original','Meta-32','Meta-128']);ax.set_ylim(5,36);ax.set_ylabel('Intended target selected (%)');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.20),ncol=3,fontsize=14);fig.tight_layout();save(fig,'slide-local-edits',out,'Richer edit families: mean and all five paired interpreter seeds')
s=read('runs/meta-structure-frozen-20261203-v1/summary.json');fig,axes=plt.subplots(1,2,figsize=(9,3.8));data=[]
for i,(condition,col) in enumerate([('original','#246685'),('meta32','#b57a22'),('meta128','#865d9e')]):
 info=s['structure'][condition]['information'];a=info['category_information_bits'];b=100*info['category_decoding_ceiling'];axes[0].bar(i,a,.55,color=col);axes[1].bar(i,b,.55,color=col);axes[0].text(i,a+.08,f'{a:.2f}',ha='center');axes[1].text(i,b+2,f'{b:.1f}%',ha='center');data.append({'condition':condition,'category_information_bits':a,'category_decoding_ceiling_percent':b})
for ax in axes:ax.set_xticks(range(3),['Original','Meta-32','Meta-128'])
axes[0].set_ylim(0,6.4);axes[0].set_ylabel('Empirical category information (bits)');axes[1].set_ylim(0,103);axes[1].set_ylabel('Best code-only category decoding (%)');fig.tight_layout();save(fig,'slide-information',data,'Same64category image bank; finite empirical distributions')
(HERE/'slide-figure-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
