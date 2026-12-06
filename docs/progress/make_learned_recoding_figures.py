"""Lossless learned-map outcomes against both identity and random recoding."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from language_regularisation.analysis.figures import save_figure
HERE=Path(__file__).resolve().parent;OUT=HERE/'assets/figures'
for p in (HERE/'assets/fonts').glob('EBGaramond-*.ttf'):font_manager.fontManager.addfont(p)
plt.rcParams.update({'font.family':'EB Garamond','font.size':17,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'stix'})
p=HERE/'learned-recoding-audit.json';a=json.loads(p.read_text());assert a['passed'];rows=a['records']
def vals(parent,condition,age,part,key='accuracy'):
 rr=sorted([r for r in rows if r['parent']==parent and r['condition']==condition and r['updates']==age and r['partition']==part],key=lambda r:r['consumer_seed']);assert len(rr)==3;return np.array([r[key] for r in rr])
def save(fig,name,data,title):
 save_figure(fig,OUT/name,title=title,data=data);fig.savefig(OUT/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(11,4.2));data=[]
for ax,age,part,title in zip(axes,[32,16384,16384],['bidirectional','old_id','old_ood'],['Early: 32 updates','Final: ID','Final: OOD']):
 for parent,col,offset in [(0,'#246685',-.17),(1,'#b57a22',.17)]:
  for i,cond in enumerate(['random','learned']):
   v=100*(vals(parent,cond,age,part)-vals(parent,'identity',age,part));ax.scatter(i+offset+np.linspace(-.035,.035,3),v,color=col,s=28,label=f'Parent {parent}' if i==0 else None);ax.plot([i+offset-.07,i+offset+.07],[v.mean()]*2,color=col,lw=3);data.extend(dict(parent=parent,condition=cond,consumer_seed=3100+j,updates=age,partition=part,delta_pp=float(x)) for j,x in enumerate(v))
 ax.axhline(0,color='#888888',lw=1);ax.set_xticks([0,1],['Random','Learned']);ax.set_xlim(-.5,1.5);ax.set_title(title);ax.set_ylabel('Change from identity (pp)')
axes[0].legend(frameon=False,fontsize=12,loc='best');fig.tight_layout();save(fig,'slide-meta-learned-recoding',data,'Exact information-preserving maps; two parents, one outerseed each, three paired fresh interpreters; fixed128outer updates, all outcomes retained')
fig,axes=plt.subplots(1,2,figsize=(10,4.2));data=[]
for ax,parent in zip(axes,[0,1]):
 for cond,col in [('identity','#555555'),('random','#b57a22'),('learned','#246685')]:
  ages=[0,1,8,32,128,512,2048,8192,16384];ys=[]
  for age in ages:
   v=vals(parent,cond,age,'bidirectional','nll');ys.append(v.mean());data.extend(dict(parent=parent,condition=cond,consumer_seed=3100+j,updates=age,nll=float(x)) for j,x in enumerate(v))
  ax.plot(ages,ys,'o-',color=col,ms=3,lw=1.5,label=cond.capitalize())
 ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,19000);ax.set_xticks([0,1,32,512,16384],['0','1','32','512','16k']);ax.set_title(f'Parent {parent}');ax.set_xlabel('Fresh-interpreter updates');ax.set_ylabel('Bidirectional NLL (nats)')
axes[0].legend(frameon=False,fontsize=12);fig.tight_layout();save(fig,'slide-meta-learned-nll',data,'Means over3nested D per parent; same finite conditional-entropy floor in allthree conditions; total NLL and accuracy remain distinct')
(HERE/'learned-recoding-figure-provenance.json').write_text(json.dumps({'learned-recoding-audit.json':hashlib.sha256(p.read_bytes()).hexdigest()},indent=2)+'\n')
print('Created2 learned-recoding figures')
