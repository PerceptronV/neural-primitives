"""Paired noise intervention: competence and message organisation, all seeds."""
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
p=HERE/'visual-noise-training-audit.json';a=json.loads(p.read_text());assert a['passed'] and a['zero_noise_models']==6

def save(fig,name,data,title):
 save_figure(fig,OUT/name,title=title,data=data);fig.savefig(OUT/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.1,4.3),sharey=True);data=[]
for ax,part,title in zip(axes,['confirmation','old_ood'],['New rendered images','Exposed OOD combinations']):
 for mode,offset,col in [('shared',0,'#26836c'),('pooled',3,'#b57a22')]:
  for gs in range(3):
   rr=[next(r for r in a['records'] if r['mode']==mode and r['generator_seed']==gs and r['partition']==part and r['condition']=='hard' and r['noise']==noise) for noise in ['unit','zero']];ax.plot([offset,offset+1],[100*r['accuracy'] for r in rr],'o-',lw=1.5,color=col,alpha=.7);data+=rr
 ax.set_xticks([0,1,3,4],['Shared\nnoise 1','Shared\nnoise 0','Pooled\nnoise 1','Pooled\nnoise 0'],fontsize=14);ax.set_title(title);ax.set_ylim(0,103);ax.set_ylabel('Hard-programme accuracy (%)')
fig.tight_layout();save(fig,'slide-visual-noise-training',data,'Adaptive paired hard-forward intervention: generator noise 1→0 only; same initialisation/data/RNG/temperatures; fixed24k, all6endpoints retained')
fig,axes=plt.subplots(1,2,figsize=(10.1,4.3));data=[]
for ax,key,scale,title in zip(axes,['all_slots_equal_fraction','bag_category_information_bits'],[100,1],['Four identical hard symbols','Information about category']):
 for mode,offset,col in [('shared',0,'#26836c'),('pooled',3,'#b57a22')]:
  for gs in range(3):
   rr=[next(r for r in a['messages'] if r['mode']==mode and r['generator_seed']==gs and r['noise']==noise) for noise in ['unit','zero']];ax.plot([offset,offset+1],[scale*r[key] for r in rr],'o-',lw=1.5,color=col,alpha=.7);data.extend(dict(**r,plotted_measure=key) for r in rr)
 ax.set_xticks([0,1,3,4],['Shared\nnoise 1','Shared\nnoise 0','Pooled\nnoise 1','Pooled\nnoise 0'],fontsize=14);ax.set_title(title)
axes[0].set_ylim(0,103);axes[0].set_ylabel('Goal images (%)');axes[1].set_ylim(0,6.3);axes[1].set_ylabel('Empirical I(category; bag), bits');fig.tight_layout();save(fig,'slide-visual-noise-information',data,'Same512 equal-weight new-bank goals; descriptive finite empirical information, not decoding accuracy; three seeds per architecture')
fig,ax=plt.subplots(figsize=(9.2,4.0));data=[]
for mode,offset,col in [('shared',0,'#26836c'),('pooled',4,'#b57a22')]:
 for i,(key,label) in enumerate([('replacement_accuracy','A→B'),('random_accuracy','Random'),('target_code_accuracy','Target code')]):
  rr=[r for r in a['edits'] if r['mode']==mode and r['criterion']=='bag' and r['group']=='all'];assert len(rr)==3
  v=[100*r[key] for r in rr];ax.scatter(offset+i+np.linspace(-.07,.07,3),v,color=col,s=32);ax.plot([offset+i-.13,offset+i+.13],[np.mean(v)]*2,color=col,lw=3);data.extend(dict(**r,plotted_measure=key,accuracy_percent=100*r[key]) for r in rr)
ax.set_xticks([0,1,2,4,5,6],['Shared\nA→B','Shared\nrandom','Shared\ntrue code','Pooled\nA→B','Pooled\nrandom','Pooled\ntrue code'],fontsize=14);ax.set_ylim(0,103);ax.set_ylabel('Held-out-context target selection (%)');fig.tight_layout();save(fig,'slide-visual-noise-edits',data,'Zero-noise models only; train-only bag-match calibration, fixed context-independent A→B substitution;2304held-out-context trials; target-code execution is a reference, not inferred edit')
(HERE/'visual-noise-figure-provenance.json').write_text(json.dumps({'visual-noise-training-audit.json':hashlib.sha256(p.read_bytes()).hexdigest()},indent=2)+'\n')
print('Created3 paired-noise slide figures')
