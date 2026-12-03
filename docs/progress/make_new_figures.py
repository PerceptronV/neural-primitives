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
# Tail-data mechanism: show both unconditional and ambiguity-controlled inputs.
s=read('runs/primitive-semantics-trace53-20261203-v1/summary.json');fig,axes=plt.subplots(1,2,figsize=(10,3.9),sharey=True);out=[]
for ax,dist,title in zip(axes,['iid','exclude53'],['Uniform IID inputs','Inputs excluding 53']):
 conds=['native','tail_shape_donor','argmax_state','uniform_tail_same_mass']
 for j,(key,label,col) in enumerate([('recipient_accuracy','Original answer','#246685'),('donor_accuracy','Donor answer','#b57a22')]):
  rr=[next(r for r in s['rows'] if r['distribution']==dist and r['condition']==c) for c in conds];vals=[100*r[key] for r in rr]
  ax.bar(np.arange(4)+(j-.5)*.32,vals,.32,label=label,color=col)
  for i,v in enumerate(vals):
   if v:ax.text(i+(j-.5)*.32,v+2,f'{v:.1f}',ha='center',fontsize=13)
  out.extend({'distribution':dist,'condition':r['condition'],'answer':label,'accuracy_percent':100*r[key]} for r in rr)
 ax.set_xticks(range(4),['Native','Donor\ntail','Hard\nstate','Uniform\ntail'],fontsize=15);ax.set_title(title);ax.set_ylim(0,114)
axes[0].set_ylabel('Exact output agreement (%)');axes[1].legend(loc='lower right',frameon=False,fontsize=13);fig.tight_layout();save(fig,'slide-tail-data',out,'The residual distribution contains input data; all1,024IID outcomes retained')
# Keep the sufficient non-neural control visible alongside search diagnostics.
s=read('runs/primitive-semantics-search-audit-20261203-v2/summary.json');family=read('runs/primitive-semantics-family-control-20261203-v1/summary.json');fig,axes=plt.subplots(1,2,figsize=(10,4.1),sharex=True,sharey=True);out=[]
methods=[('raw4','Raw-symbol beam'),('macro4','Macro beam'),('random4','Random phrases'),('compiler_macro4','Macro compiler (4)'),('compiler_macro8','Macro compiler (8)'),('family_only','Known-family solver')]
for ax,part,title in zip(axes,['test_ood','independent'],['Historical OOD','New function IDs (harder)']):
 for i,(method,label) in enumerate(methods):
  if method=='family_only':
   r=next(r for r in family['rows'] if r['partition']==part);value=100*r['correct']/r['queries']
  else:r=next(r for r in s['rows'] if r['partition']==part and r['method']==method);value=100*r['accuracy']
  ax.barh(i,value,color='#777777' if method=='family_only' else '#26836c' if 'compiler' in method else '#246685');ax.text(value+1,i,f'{value:.1f}%',va='center',fontsize=13);out.append({'partition':part,'method':method,'accuracy_percent':value})
 ax.set_yticks(range(6),[label for _,label in methods],fontsize=15);ax.set_xlim(0,118);ax.set_title(title);ax.set_xlabel('Exact-query accuracy (%)');ax.grid(axis='y',visible=False)
axes[0].invert_yaxis();fig.tight_layout();save(fig,'slide-search-family',out,'Explicit family knowledge solves all4,200queries; neural compilers measure constrained reachability')
(HERE/'slide-figure-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
