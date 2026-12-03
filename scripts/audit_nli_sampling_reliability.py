"""Frozen six-checkpoint audit: categorical sampling reliability versus displayed softness."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
import torch
from experiments.nli_paper_control.model import make_pair,set_temperatures
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.common.provenance import module_hash,write_json
from language_regularisation.analysis.figures import save_figure,use_headless
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/nli-sampling-reliability-20261203-v1'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bound(v,eta):return 1/(1+(v-1)*np.exp(-v/(eta*np.sqrt(v-1))))
def main():
 OUT.mkdir(exist_ok=False,parents=True);torch.set_num_threads(2);torch.set_grad_enabled(False)
 sources=[('512 warm','runs/nli-paper-gumbel-20261103-v2/training'),('512 cold','runs/nli-4x512-gen01-int05-20261117-v1/training'),('16 warm','runs/nli-4x16-temp05-20261115-v5/training')]
 data=ROOT/'runs/nli-paper-control-20261103-v1/dataset';idx=np.arange(1024);x=np.load(data/'train_fit.x.npy',mmap_mode='r');y=np.load(data/'train_fit.y.npy',mmap_mode='r')
 write_json(OUT/'request.json',{'models':sources,'endpoints':['best-id-diagnostic.pt','checkpoint.pt'],'train_episode_indices':idx.tolist(),'support_pairs':[0,1,2],'no_query_labels_or_evaluator_metadata_used':True,'device':'cpu','source_sha256':sha(__file__),'interpretation':'Descriptive checkpoint audit, one historical training seed. Symbol agreement is not task accuracy. Best checkpoints were selected by historical ID validation, not this analysis.'})
 rows=[];proof=[]
 for family,folder in sources:
  for kind in ['best-id-diagnostic.pt','checkpoint.pt']:
   path=ROOT/folder/kind;s=torch.load(path,map_location='cpu',weights_only=False);g,d=make_pair(SymbolicConfig(**s['model_config']),s['config']['annealing']);g.load_state_dict(s['producer']);set_temperatures(g,d,s['config']['annealing'],s['update']);g.eval();before=module_hash(g);assert before==s['producer_hash'];del d
   scores=[];probs=[]
   for start in range(0,1024,32):
    xx=torch.tensor(np.array(x[idx[start:start+32],:3])).long()+1;yy=torch.tensor(np.array(y[idx[start:start+32],:3])).long()+1;p=g(xx,yy);scores.append(p.diagnostics['normalised_scores'].numpy());probs.append(p.values.numpy())
   u=np.concatenate(scores);v=u.shape[-1];u64=torch.tensor(u,dtype=torch.float64);greedy=u64.argmax(-1)
   assert np.abs(u.mean(-1)).max()<2e-6
   assert (u.var(-1)<=1+2e-6).all()
   assert not g.score_norm.elementwise_affine
   for eta in [1.,.5,.25]:
    probability=(u64/eta).softmax(-1).gather(-1,greedy[...,None]).squeeze(-1).numpy();ceiling=bound(v,eta)
    assert probability.max()<=ceiling+1e-6
    rows.append({'family':family,'endpoint':kind,'update':s['update'],'vocabulary':v,'generator_temperature':g.config.temperature,'noise_scale':eta,'mean_modal_slot_probability':float(probability.mean()),'maximum_modal_slot_probability':float(probability.max()),'mean_all_four_modal_probability':float(probability.prod(-1).mean()),'mean_noiseless_softmax_peak':float(np.concatenate(probs).max(-1).mean()),'theoretical_max_slot_probability':float(ceiling),'checkpoint_sha256':sha(path),'producer_hash':before,'calibration_episodes':1024})
   name=family.replace(' ','-')+'-'+str(s['update']);np.savez_compressed(OUT/f'{name}.npz',normalised_scores=u,noiseless_probabilities=np.concatenate(probs),indices=idx)
   assert before==module_hash(g);proof.append({'family':family,'update':s['update'],'unchanged_generator':True,'variance_bound_passed':True,'source_hashes':s['source_hashes']})
 write_json(OUT/'summary.json',{'rows':rows,'not_task_accuracy':True});write_json(OUT/'verification.json',{'passed':True,'checks':proof,'data_manifest_sha256':sha(data/'manifest.json')})
 plt=use_headless();fig,axes=plt.subplots(1,2,figsize=(11,4));xx=np.arange(6);labels=[]
 for i,(family,folder) in enumerate(sources):
  for j,kind in enumerate(['best-id-diagnostic.pt','checkpoint.pt']):
   labels.append(family+'\n'+('best ID' if j==0 else 'final'))
 for k,(eta,col) in enumerate([(1.,'tab:blue'),(.5,'tab:orange'),(.25,'tab:green')]):
  rr=[r for r in rows if r['noise_scale']==eta]
  for ax,key in zip(axes,['mean_modal_slot_probability','mean_all_four_modal_probability']):ax.bar(xx+(k-1)*.24,[100*r[key] for r in rr],.23,label=f'Noise scale {eta:g}',color=col)
 for ax,title in zip(axes,['One slot agrees with its noiseless argmax','All four slots agree']):ax.set_xticks(xx,labels,fontsize=9);ax.set_ylim(0,105);ax.set_ylabel('Probability (%)');ax.set_title(title);ax.grid(axis='x',visible=False)
 axes[0].legend(frameon=False,fontsize=9);fig.tight_layout();save_figure(fig,OUT/'sampling-reliability',title='Fixed learned logits; analytic independent-Gumbel probabilities, not task accuracy',data=rows);fig.savefig(OUT/'sampling-reliability.png',bbox_inches='tight',dpi=180);plt.close(fig);shutil.copy(__file__,OUT/'executed_source.py')
 print(json.dumps([{k:r[k] for k in ['family','update','noise_scale','mean_modal_slot_probability','mean_all_four_modal_probability','mean_noiseless_softmax_peak']} for r in rows],indent=2))
if __name__=='__main__':main()
