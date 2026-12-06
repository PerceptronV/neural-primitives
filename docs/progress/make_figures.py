"""Data-derived class figures; all source paths and hashes are exported."""
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from language_regularisation.analysis.figures import save_figure

ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent/'assets/figures'
OUT.mkdir(parents=True,exist_ok=True)
for p in (OUT.parent/'fonts').glob('EBGaramond-*.ttf'):font_manager.fontManager.addfont(p)
plt.rcParams.update({'font.family':'EB Garamond','font.size':16,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'pdf.fonttype':42,'mathtext.fontset':'stix'})
C={'original':'#246685','meta32':'#b57a22','meta128':'#865d9e'}
NAME={'original':'Original','meta32':'Meta-32','meta128':'Meta-128'}
evidence={}
def read(rel):
 p=ROOT/rel;evidence[rel]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def save(fig,name,rows,title):
 save_figure(fig,OUT/name,title=title,data=rows)
 fig.savefig(OUT/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)

s=read('runs/nli-ood-hard-soft-comparison-20261203-v1/summary.json')
fig,ax=plt.subplots(figsize=(9,3.6));rows=[]
methods=[('direct','Direct'),('prior','Sample only'),('search','Gradient search'),('hard_search','Search + harden')]
for j,(key,label,color) in enumerate([('warm100k','Generator endpoint 0.5','#246685'),('cold63k','Generator endpoint 0.1; 63k checkpoint','#b57a22')]):
 vals=[]
 for method,methodlabel in methods:
  q=s['runs'][key]['partitions']['test_ood']['conditions'][method];v=q['accuracy']*100;vals.append(v)
  rows.append({'run':key,'method':method,'correct':q['correct'],'queries':3000,'accuracy_percent':v})
 xx=np.arange(4)+(j-.5)*.34;bars=ax.bar(xx,vals,.32,color=color,label=label)
 for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.65,f'{v:.1f}',ha='center',fontsize=14)
ax.set_xticks(range(4),[x[1] for x in methods]);ax.set_ylim(0,32);ax.set_ylabel('OOD exact accuracy (%)');ax.legend(frameon=False,fontsize=13,loc='upper left');fig.tight_layout()
save(fig,'nli-search',rows,'Frozen NLI: 1,000 paired composition tasks / 3,000 queries; one training seed')

p='runs/shape-teachability-information-20261203-v3';summary=read(p+'/summary.json');curves={};rows=[]
for label in C:
 curves[label]=[]
 for seed in range(3100,3105):
  c=read(f'{p}/learners/{label}-{seed}/curve.json');curves[label].append(c)
  for r in c:
   for kind in ['old_id','old_ood','bidirectional']:
    rows.append({'condition':label,'seed':seed,'updates':r['updates'],'examples_seen':r['examples_seen'],'evaluation':kind,'accuracy_percent':100*r[kind]['accuracy']})
fig,ax=plt.subplots(figsize=(9,3.6))
for label in C:
 x=np.array([r['examples_seen'] for r in curves[label][0]]);y=np.array([[100*r['bidirectional']['accuracy'] for r in c] for c in curves[label]])
 for yy in y:ax.plot(x,yy,color=C[label],alpha=.18,lw=.8)
 ax.plot(x,y.mean(0),color=C[label],lw=2.5,label=NAME[label])
ax.set_xscale('symlog',linthresh=128);ax.set_ylim(10,100);ax.set_xlabel('Training examples seen by a fresh interpreter');ax.set_ylabel('Exact accuracy (%)');ax.legend(frameon=False);fig.tight_layout()
save(fig,'shape-acquisition',rows,'Fresh interpreters: complete bidirectional evaluation; 5 paired decoder seeds')

fig,ax=plt.subplots(figsize=(8,3.5));rows=[]
for i,label in enumerate(C):
 vals=np.array([c[-1]['old_id']['accuracy'] for c in curves[label]])*100
 ceiling=summary['collision_ceilings'][label]['old_id']['ceiling']*100
 ax.bar(i,vals.mean(),.55,color=C[label],alpha=.85);ax.scatter(i+np.linspace(-.13,.13,5),vals,color='black',s=20,zorder=3)
 ax.plot([i-.36,i+.36],[ceiling]*2,'--',color='#333333',lw=1.5)
 ax.text(i,ceiling+.25,f'ceiling {ceiling:.2f}%',ha='center',fontsize=14)
 for seed,v in zip(range(3100,3105),vals):rows.append({'condition':label,'seed':seed,'accuracy_percent':v,'collision_ceiling_percent':ceiling})
ax.set_xticks(range(3),list(NAME.values()));ax.set_ylim(92,101);ax.set_ylabel('ID exact accuracy (%)');fig.tight_layout()
save(fig,'shape-collision-ceilings',rows,'Same board + same code + different targets: an irreducible error')

fig,ax=plt.subplots(figsize=(8,3.5));rows=[]
for label in C:
 x=[c[-1]['old_id']['accuracy']*100 for c in curves[label]];y=[c[-1]['old_ood']['accuracy']*100 for c in curves[label]]
 ax.scatter(x,y,color=C[label],s=45,alpha=.7);ax.scatter(np.mean(x),np.mean(y),color=C[label],s=160,marker='D',edgecolor='black',label=NAME[label])
 for seed,xx,yy in zip(range(3100,3105),x,y):rows.append({'condition':label,'seed':seed,'id_percent':xx,'ood_percent':yy})
ax.set_xlabel('ID exact accuracy (%)');ax.set_ylabel('Original OOD accuracy (%)');ax.set_xlim(94.8,100.3);ax.set_ylim(35,70);ax.legend(frameon=False,loc='upper right');fig.tight_layout()
save(fig,'shape-tradeoff',rows,'Meta-training redistributes performance; it does not uniformly improve acquisition')

fig,ax=plt.subplots(figsize=(9,3.5));rows=[]
for j,label in enumerate(C):
 vals=[]
 es=[read(f'{p}/learners/{label}-{seed}/edit-summary.json') for seed in range(3100,3105)]
 for kind in ['unchanged','random','edited','target_code']:
  yy=[100*(np.mean([e[f'random{k}']['accuracy'] for k in range(10)]) if kind=='random' else e[kind]['accuracy']) for e in es]
  vals.append(np.mean(yy))
  rows.extend({'condition':label,'seed':seed,'edit':kind,'accuracy_percent':v} for seed,v in zip(range(3100,3105),yy))
 ax.bar(np.arange(4)+(j-1)*.24,vals,.23,color=C[label],label=NAME[label])
ax.set_xticks(range(4),['Unchanged','Random edit','Fitted edit','True target code']);ax.set_ylabel('Intended target selected (%)');ax.set_ylim(0,100);ax.legend(frameon=False);fig.tight_layout()
save(fig,'shape-edits',rows,'Frozen slot-overwrite edits: held-out factor contexts, fixed final interpreters')

s=read('runs/object-selection-20261027-continuous-encoder-seeds1-5-v1/comparison-v1/summary.json')
rs=[r for r in s['rows'] if r['encoder_seed'] in [1,2,3,4,5]]
fig,ax=plt.subplots(figsize=(7.3,3.7));rows=[]
for r in rs:
 vals=[100*r['global_size_edit'],100*r['conditional_size_edit']]
 ax.plot([0,1],vals,'o-',color='#246685',alpha=.6,lw=1.6)
 rows.append({'encoder_seed':r['encoder_seed'],'global_size_edit_percent':vals[0],'conditional_size_edit_percent':vals[1]})
means=np.mean([[r['global_size_edit_percent'],r['conditional_size_edit_percent']] for r in rows],axis=0)
for i,v in enumerate(means):ax.text(i+.06,v+2,f'mean {v:.1f}%',fontsize=18)
ax.set_xticks([0,1],['One global size edit','Colour-conditioned size edit']);ax.set_xlim(-.2,1.5);ax.set_ylim(0,100);ax.set_ylabel('Intended target selected (%)');fig.tight_layout()
save(fig,'conditional-geometry',rows,'Five independent encoders: context-dependent size transformations replicate')

# Real images from an audited same-code counterexample; no generated substitutes.
manifest=read('runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset/manifest.json')
bank=np.load(ROOT/'runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset/images.npy',mmap_mode='r')
coll=read(p+'/meta32-old_id-collisions.json')
rows_id=manifest['splits']['val_id'];code=np.load(ROOT/p/'meta32-codes.npy')
witness=next(w for w in coll['witnesses'] if len(w['targets'])==2)
board=witness['board'];targets=list(map(int,witness['targets']))
goals=[]
for target in targets:
 r=next(r for r in rows_id if r['candidates']==board and r['target']==target and code[r['goal']].tolist()==witness['code']);goals.append(r['goal'])
for i,image_id in enumerate(goals):Image.fromarray(bank[image_id]).save(OUT/f'collision-goal-{i}.png')
for i,image_id in enumerate(board):Image.fromarray(bank[image_id]).save(OUT/f'collision-candidate-{i}.png')
(OUT/'collision-witness.json').write_text(json.dumps({'code':witness['code'],'board':board,'targets':targets,'goals':goals,'goal_categories':[manifest['images'][i]['category'] for i in goals]},indent=2)+'\n')
# A compact task illustration uses exact rendered observations from the same bank.
for i,cat in enumerate([(0,0,0),(0,3,0),(1,0,0),(0,0,1)]):
 image_id=next(j for j,r in enumerate(manifest['images']) if r['id'].startswith('val_id/goal/') and tuple(r['category'])==cat)
 Image.fromarray(bank[image_id]).save(OUT/f'shape-example-{i}.png')
OUT.parent.parent.joinpath('evidence-sources.json').write_text(json.dumps(evidence,indent=2)+'\n')
print('Generated source-bound historical figures and real image assets')
