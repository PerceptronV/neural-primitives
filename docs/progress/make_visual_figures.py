"""Readable scientific slide variants of completed visual controls, with source hashes."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from language_regularisation.analysis.figures import save_figure
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=HERE/'assets/figures';provenance={}
for p in (HERE/'assets/fonts').glob('EBGaramond-*.ttf'):font_manager.fontManager.addfont(p)
plt.rcParams.update({'font.family':'EB Garamond','font.size':17,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'stix'})
def read(path):
 p=ROOT/path;provenance[path]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def readcsv(path):
 p=ROOT/path;provenance[path]=hashlib.sha256(p.read_bytes()).hexdigest()
 with p.open() as f:return list(csv.DictReader(f))
def save(fig,name,data,title):
 save_figure(fig,OUT/name,title=title,data=data);fig.savefig(OUT/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
modes=['whole','pooled','shared','slot_specific'];labels=['Whole','Pooled','Shared','Slot-specific'];cols=['#246685','#b57a22','#26836c','#865d9e']
rows=readcsv('runs/visual-nli-analysis-20261203-v2/all-twelve-accuracy.csv');fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True);out=[]
for ax,part,title in zip(axes,['confirmation','old_ood'],['New rendered images','Exposed OOD combinations']):
 for i,mode in enumerate(modes):
  for off,cond,marker in [(-.1,'hard','o'),(.1,'soft','x')]:
   rr=[r for r in rows if r['mode']==mode and r['partition']==part and r['condition']==cond and r['group']=='all'];assert len(rr)==3,(part,mode,cond,len(rr));vals=[100*float(r['accuracy']) for r in rr]
   ax.scatter(i+off+np.linspace(-.035,.035,3),vals,color=cols[i],marker=marker,s=42,label=cond if i==0 else None);ax.plot([i+off-.07,i+off+.07],[np.mean(vals)]*2,color=cols[i],lw=2);out.extend(rr)
 ax.set_xticks(range(4),labels,rotation=15);ax.set_ylim(0,103);ax.set_title(title);ax.set_ylabel('Accuracy (%)')
axes[0].legend(frameon=False,fontsize=15,loc='lower left');fig.tight_layout();save(fig,'slide-visual-primary',out,'All12 fixed24k endpoints; dots are independent generator seeds, bars are means; failed pooled seed retained')
rows=read('runs/visual-nli-extras-20261203-v2/code-statistics.json')['rows'];fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True);out=[]
for i,mode in enumerate(modes):
 rr=[r for r in rows if r['mode']==mode and r['training_channel']=='relaxed'];out.extend(rr)
 for ax,key,scale in zip(axes,['all_slots_equal_fraction','ordered_entropy_bits'],[100,1]):
  vals=[scale*r[key] for r in rr];ax.bar(i,np.mean(vals),width=.5,color=cols[i],alpha=.75);ax.scatter(i+np.linspace(-.08,.08,3),vals,color='black',s=28,zorder=3)
for ax in axes:ax.set_xticks(range(4),labels,rotation=15)
axes[0].set_ylabel('All four hard IDs identical (%)');axes[0].set_ylim(0,105);axes[1].set_ylabel('Empirical message entropy (bits)');axes[1].set_ylim(0,6.3);fig.tight_layout();save(fig,'slide-visual-repetition',out,'512 equal-weight independent goal images; numeric IDs are not interchangeable meanings in position-specific models')
rows=read('runs/visual-nli-noisy-validation-20261203-v1/summary.json')['rows'];fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True);out=[]
conds=['deterministic_soft','deterministic_hard','noisy_soft','noisy_hard'];names=['Soft\nno noise','Hard\nMAP','Soft\nGumbel','Hard\nGumbel']
for ax,channel,title in zip(axes,['relaxed','hard_forward'],['Shared: relaxed training','Shared: hard-forward training']):
 for seed,col in enumerate(['#246685','#b57a22','#26836c']):
  rr=[next(r for r in rows if r['mode']=='shared' and r['seed']==seed and r['training_channel']==channel and r['condition']==cond) for cond in conds];vals=[100*r['accuracy'] for r in rr];ax.plot(range(4),vals,'o-',color=col,label=f'Seed {seed}',lw=1.7);out.extend(rr)
 ax.set_xticks(range(4),names,fontsize=15);ax.set_ylim(70,100);ax.set_ylabel('Accuracy (%)');ax.set_title(title)
axes[0].legend(frameon=False,fontsize=13,loc='lower left');fig.tight_layout();save(fig,'slide-visual-noise',out,'Same1024newboards;8paired noise draws;64category-cluster uncertainty retained in source; no updates')
rows=read('runs/visual-nli-extras-20261203-v2/hard-forward-followup.json')['rows'];fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True);out=[]
for ax,part,title in zip(axes,['confirmation','old_ood'],['New rendered images','Exposed OOD combinations']):
 for mode,xbase,col in [('shared',0,'#26836c'),('pooled',3,'#b57a22')]:
  for seed in range(3):
   rr=[next(r for r in rows if r['mode']==mode and r['seed']==seed and r['partition']==part and r['training_channel']==ch and r['validation_channel']=='hard') for ch in ['relaxed','hard_forward']];ax.plot([xbase,xbase+1],[100*r['accuracy'] for r in rr],'o-',color=col,alpha=.7,lw=1.5);out.extend(rr)
 ax.set_xticks([0,1,3,4],['Shared\nrelaxed','Shared\nSTE','Pooled\nrelaxed','Pooled\nSTE'],fontsize=14);ax.set_title(title);ax.set_ylabel('Hard-programme accuracy (%)');ax.set_ylim(0,103)
fig.tight_layout();save(fig,'slide-visual-hard-training',out,'Adaptive matched hard-forward intervention; same initial weights/data/noise, allthree paired seeds retained')
rows=read('runs/visual-nli-extras-20261203-v2/native-ceilings.json')['rows'];rr=[r for r in rows if r['mode']=='shared' and r['training_channel']=='relaxed' and r['partition']=='old_id'];assert len(rr)==3;fig,ax=plt.subplots(figsize=(8.8,3.8));out=[]
for i,(key,label,col) in enumerate([('soft_accuracy','Observed soft','#246685'),('native_ceiling','Best possible hard','#999999'),('hard_accuracy','Observed hard','#b57a22')]):
 vals=[100*r[key] for r in rr];ax.plot([i-.16,i+.16],[np.mean(vals)]*2,color=col,lw=4);ax.scatter(i+np.linspace(-.08,.08,3),vals,color=col,s=30,zorder=3);ax.text(i,np.mean(vals)+1.8,f'{np.mean(vals):.2f}%',ha='center');out.extend({'seed':r['seed'],'measure':key,'accuracy_percent':100*r[key]} for r in rr)
ax.set_xticks(range(3),['Observed soft','Hard-code ceiling','Observed hard']);ax.set_ylim(70,101);ax.set_ylabel('Original ID accuracy (%)');fig.tight_layout();save(fig,'slide-visual-floor',out,'Same-board/code empirical oracle ceiling; changing D cannot recover distinctions absent from hard messages')
(HERE/'visual-figure-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
print('Created5auditable visual slide figures')
