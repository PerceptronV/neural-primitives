"""Fresh-interpreter plots using independently audited counts; three G units."""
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
p=HERE/'visual-acquisition-audit.json';a=json.loads(p.read_text());assert a['passed'] and a['cells']==36
modes=['whole','pooled','shared','slot_specific'];labels=['Whole','Pooled','Shared','Slot-specific'];cols=['#246685','#b57a22','#26836c','#865d9e']
def save(fig,name,data,title):
 save_figure(fig,OUT/name,title=title,data=data);fig.savefig(OUT/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4.3));data=[]
for i,mode in enumerate(modes):
 steps=sorted(set(r['updates'] for r in a['curves']));v=[]
 for step in steps:
  per_g=[np.mean([r['accuracy'] for r in a['curves'] if r['mode']==mode and r['generator_seed']==g and r['condition']=='hard' and r['updates']==step])*100 for g in range(3)];v.append(np.mean(per_g))
  data.extend(dict(mode=mode,measure='old_id_curve',updates=step,generator_seed=g,accuracy_percent=float(x)) for g,x in enumerate(per_g))
 axes[0].plot(steps,v,'o-',color=cols[i],label=labels[i],ms=3,lw=1.6)
 per_g=[np.mean([r['accuracy'] for r in a['records'] if r['mode']==mode and r['generator_seed']==g and r['condition']=='hard' and r['partition']=='confirmation'])*100 for g in range(3)]
 axes[1].scatter(i+np.linspace(-.07,.07,3),per_g,s=36,color=cols[i]);axes[1].plot([i-.15,i+.15],[np.mean(per_g)]*2,color=cols[i],lw=3)
 data.extend(dict(mode=mode,measure='new_render_final',updates=8192,generator_seed=g,accuracy_percent=float(x)) for g,x in enumerate(per_g))
axes[0].set_xscale('symlog',linthresh=128);axes[0].set_xlim(0,10000);axes[0].set_xticks([0,128,1024,8192],['0','128','1k','8k']);axes[0].set_xlabel('Fresh-interpreter updates');axes[0].set_ylabel('Original ID accuracy (%)');axes[0].set_title('Acquisition from hard messages');axes[0].legend(frameon=False,fontsize=12,loc='lower right');axes[1].set_xticks(range(4),labels,rotation=15);axes[1].set_ylabel('New-render accuracy (%)');axes[1].set_title('All36 final assessments')
for ax in axes:ax.set_ylim(0,103)
fig.tight_layout();save(fig,'slide-visual-fresh',data,'Three generator seeds, each averaged across3 fresh whole-message interpreters; frozen hard G, fresh perception and optimiser,8192×128 examples; collapsed G retained')
fig,axes=plt.subplots(1,3,figsize=(10.5,4),sharey=True);data=[]
for ax,group,title in zip(axes,['id_target_id_board','id_target_ood_board','ood_target'],['ID target / ID board','ID target / OOD board','OOD target']):
 for g,col in enumerate(['#246685','#b57a22','#26836c']):
  rr=[r for r in a['contexts'] if r['mode']=='shared' and r['partition']=='confirmation' and r['group']==group and r['generator_seed']==g];assert len(rr)==3
  v=[100*np.mean([r[key] for r in rr]) for key in ['resident_accuracy','fresh_accuracy']];ax.plot([0,1],v,'o-',color=col,lw=1.6,label=f'G seed {g}');data.extend(dict(group=group,generator_seed=g,interpreter=kind,accuracy_percent=float(x),records=rr[0]['records']) for kind,x in zip(['resident','fresh'],v))
 ax.set_xticks([0,1],['Resident','Fresh']);ax.set_xlim(-.2,1.2);ax.set_title(title,fontsize=16);ax.set_ylim(45,100)
axes[0].set_ylabel('New-render accuracy (%)');axes[0].legend(frameon=False,fontsize=12,loc='lower left');fig.tight_layout();save(fig,'slide-visual-fresh-context',data,'Shared hard G only; each fresh point averages3 new D; evaluator-only membership; resident/fresh ages differ; all held-out-target failures retained')
(HERE/'visual-acquisition-figure-provenance.json').write_text(json.dumps({'visual-acquisition-audit.json':hashlib.sha256(p.read_bytes()).hexdigest()},indent=2)+'\n')
print('Created2 independently audited fresh-interpreter figures')
