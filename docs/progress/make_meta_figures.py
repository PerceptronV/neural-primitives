"""Slide-sized figures from the independent 45-cell acquisition audit."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from language_regularisation.analysis.figures import save_figure
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=HERE/'assets/figures'
for p in (HERE/'assets/fonts').glob('EBGaramond-*.ttf'):font_manager.fontManager.addfont(p)
plt.rcParams.update({'font.family':'EB Garamond','font.size':17,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'stix'})
p=HERE/'meta-evidence-audit.json';audit=json.loads(p.read_text());assert audit['complete'] and audit['completed_cells']==45
rows=audit['records'];A='meta-structure-anchor-20261203-v2/acquisition';B='meta-structure-anchor-parent-seed1-20261203-v1/acquisition';RA='meta-structure-bijection-20261203-v1';RB='meta-structure-bijection-parent1-20261203-v1'
def values(campaign,condition,step,part,key='accuracy'):
 rr=sorted([r for r in rows if r['campaign']==campaign and r['condition']==condition and r['updates']==step and r['split']==part],key=lambda r:r['consumer_seed']);assert len(rr)==3
 return np.array([r[key] for r in rr])
def save(fig,name,data,title):
 save_figure(fig,OUT/name,title=title,data=data);fig.savefig(OUT/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.4,4.2));data=[]
for ax,step,part,title in zip(axes,[32,16384],['bidirectional','old_id'],['Early acquisition: 32 updates','Final ID: 16,384 updates']):
 for i,(camp,outer) in enumerate([(A,0),(A,1),(B,0)]):
  base=values(camp,'original',step,part)
  for off,condition,label,col in [(-.22,'meta','Meta','#b57a22'),(0,'anchored_meta','Meta + anchor','#26836c'),(.22,'anchor','Anchor','#246685')]:
   v=(values(camp,f'{condition}_{outer}',step,part)-base)*100
   ax.scatter(i+off+np.linspace(-.04,.04,3),v,s=30,color=col,label=label if i==0 else None)
   ax.plot([i+off-.075,i+off+.075],[v.mean()]*2,color=col,lw=3)
   data.extend(dict(parent=0 if camp==A else 1,outer_seed=outer,condition=condition,consumer_seed=3100+j,updates=step,partition=part,accuracy_delta_pp=float(x)) for j,x in enumerate(v))
 ax.axhline(0,color='#777777',lw=1);ax.set_xticks(range(3),['Parent 0\nouter 0','Parent 0\nouter 1','Parent 1\nouter 0']);ax.set_title(title);ax.set_ylabel('Change from own parent (pp)')
axes[0].legend(frameon=False,fontsize=13,loc='upper right');fig.tight_layout();save(fig,'slide-meta-tradeoff',data,'Three paired fresh interpreters per endpoint; two parent generators, with two outer seeds only for parent0')
fig,axes=plt.subplots(1,2,figsize=(10,4.1),sharey=True);data=[]
for ax,part,title in zip(axes,['old_id','old_ood'],['ID recovered after recoding','OOD accuracy falls']):
 for parent,camp,rec,col,offset in [(0,A,RA,'#246685',0),(1,B,RB,'#b57a22',3)]:
  orig=values(camp,'original',16384,part)*100;scr=values(rec,'original_scrambled',16384,part)*100
  for j in range(3):ax.plot([offset,offset+1],[orig[j],scr[j]],'o-',color=col,alpha=.65,lw=1.4)
  for k,v in enumerate([orig,scr]):
   ax.plot([offset+k-.1,offset+k+.1],[v.mean()]*2,color=col,lw=3)
   ax.text(offset+k,v.mean()+2.8,f'{v.mean():.1f}',ha='center',fontsize=14,color=col)
  data.extend(dict(parent=parent,consumer_seed=3100+j,partition=part,original_accuracy=float(orig[j]),recoded_accuracy=float(scr[j])) for j in range(3))
 ax.set_xticks([0,1,3,4],['Parent 0\noriginal','Parent 0\nrecoded','Parent 1\noriginal','Parent 1\nrecoded'],fontsize=13);ax.set_title(title);ax.set_ylim(0,108);ax.set_ylabel('Final accuracy (%)')
fig.tight_layout();save(fig,'slide-meta-lossless',data,'Same total bijection across parents; exact information/collision preservation; D retrained from scratch with paired initial weights and samples')
fig,axes=plt.subplots(1,2,figsize=(10,4.1),sharey=True);data=[]
for ax,parent,camp,rec in zip(axes,[0,1],[A,B],[RA,RB]):
 for condition,col in [('original','#246685'),('meta_0','#b57a22')]:
  for use_rec,style in [(False,'-'),(True,'--')]:
   steps=[0,1,8,32,128];ys=[]
   for step in steps:
    v=values(rec if use_rec else camp,condition+'_scrambled' if use_rec else condition,step,'bidirectional')*100;ys.append(v.mean());data.extend(dict(parent=parent,condition=condition,recoded=use_rec,consumer_seed=3100+j,updates=step,accuracy_percent=float(x)) for j,x in enumerate(v))
   ax.plot(steps,ys,style,color=col,marker='o',ms=4,label=('Meta' if condition=='meta_0' else 'Original')+(' recoded' if use_rec else ''))
 ax.axvline(32,color='#999999',lw=1,ls=':');ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,145);ax.set_xticks([0,1,8,32,128],[0,1,8,32,128]);ax.set_title(f'Parent {parent}');ax.set_xlabel('Fresh-interpreter updates');ax.set_ylabel('Bidirectional accuracy (%)')
axes[0].legend(frameon=False,fontsize=12,loc='upper left');fig.tight_layout();save(fig,'slide-meta-early-recoding',data,'Three fresh interpreters per curve; one fixed permutation; the meta-specific interaction does not replicate uniformly across parents')
(HERE/'meta-figure-provenance.json').write_text(json.dumps({'meta-evidence-audit.json':hashlib.sha256(p.read_bytes()).hexdigest()},indent=2)+'\n')
print('Created3 meta-learning figures from all45 audited cells')
