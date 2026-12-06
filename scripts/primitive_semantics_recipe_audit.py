"""Compare historical/current categorical model paths under identical RNG and Adam."""
import importlib.util,json,difflib
from pathlib import Path
import numpy as np,torch
from primitive_semantics_nli import ROOT,DATA
from experiments.nli_paper_control import model as current
from experiments.nli_paper_control.dynamics import reuse_coefficient
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

oldroot=ROOT/'runs/nli-4x512-gen01-int05-20261117-v1/training/source';newroot=ROOT/'runs/primitive-semantics-seed1-20261203-v1/source';out=ROOT/'runs/primitive-semantics-seed1-20261203-v1/recipe-audit';out.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('historical_nli_model',oldroot/'experiments/nli_paper_control/model.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
config=json.loads((ROOT/'configs/primitive_semantics/seed1_63k.json').read_text());cfg=SymbolicConfig(**config['model']);torch.set_num_threads(2)
files=['experiments/nli_paper_control/model.py','experiments/nli_paper_control/run.py','experiments/nli_paper_control/data.py','src/language_regularisation/models/symbolic/shared/consumers.py','src/language_regularisation/models/symbolic/nli/producer.py','src/language_regularisation/models/symbolic/shared/channel.py','src/language_regularisation/training/core.py']
source={}
for p in files:
 a=(oldroot/p).read_text();b=(newroot/p).read_text();source[p]={'historical_sha256':checksum(oldroot/p),'current_sha256':checksum(newroot/p),'identical':a==b};(out/(Path(p).name+'.diff')).write_text(''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True))))
pairs=[]
for module in [old,current]:
 torch.manual_seed(1);g,d=module.make_pair(cfg,config['annealing']);g.train();d.train();parameters=list(g.parameters())+list(d.parameters());pairs.append((g,d,parameters,torch.optim.Adam(parameters,lr=config['learning_rate'])))
initial=[{'producer':module_hash(g),'consumer':module_hash(d)} for g,d,_,_ in pairs];assert initial[0]==initial[1]
x=torch.from_numpy(np.array(np.load(DATA/'train_fit.x.npy',mmap_mode='r')[:4])).long()+1;y=torch.from_numpy(np.array(np.load(DATA/'train_fit.y.npy',mmap_mode='r')[:4])).long()+1
rows=[]
for i,step in enumerate([1,2,1000,10000,63000]):
 results=[]
 for module,(g,d,parameters,opt) in zip([old,current],pairs):
  torch.manual_seed(5500+i);module.set_temperatures(g,d,config['annealing'],step);opt.zero_grad(set_to_none=True);loss,detail=module.objective(g,d,x,y,config['reuse_weight']);loss.backward();grads=[p.grad.clone() for p in parameters];norm=torch.nn.utils.clip_grad_norm_(parameters,config['gradient_clip']);opt.step();results.append((loss.detach(),grads,[p.detach().clone() for p in parameters],torch.get_rng_state(),float(norm)))
 a,b=results;assert torch.equal(a[0],b[0]);assert all(torch.equal(u,v) for u,v in zip(a[1],b[1]));assert all(torch.equal(u,v) for u,v in zip(a[2],b[2]));assert torch.equal(a[3],b[3]);rows.append({'schedule_step':step,'loss':float(a[0]),'gradient_norm':a[4],'loss_gradients_adam_parameters_rng_bitwise_equal':True})
assert all(reuse_coefficient(config,step)==config['reuse_weight'] for step in range(63001))
actual=json.loads((ROOT/'runs/primitive-semantics-seed1-20261203-v1/initialisation.json').read_text())['fresh_hashes'];assert actual==initial[1]
write_json(out/'summary.json',{'source_comparison':source,'initial_hashes':initial,'match_live_initialisation':True,'controlled_updates':rows,'constant_reuse_all63001_steps':True,'not_full_trajectory_replay':True,'interpretation':'Current additions are disabled continuous-channel/diagnostic branches for this config; categorical producer/consumer/channel and data/sampler core sources identical. Five controlled Adam updates at declared schedule points match bitwise on CPU. This validates recipe semantics, not a bitwise repeat across different model seeds.'});print(json.dumps(rows))
