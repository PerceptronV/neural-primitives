"""Exact historical53-trace replay and causal data-tail/skip-gate controls."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from primitive_semantics_replication import FullExecutor
from primitive_semantics_nli import ROOT,score
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import write_json,module_hash
from language_regularisation.analysis.figures import save_figure,use_headless
from experiments.nli_paper_control.data import checksum

HISTORY=ROOT/'runs/nli-validation-traces-20261104-v1'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True);torch.set_num_threads(2);torch.set_grad_enabled(False)
 report=json.loads((HISTORY/'report.json').read_text());request=json.loads((HISTORY/'request.json').read_text());checkpoint=ROOT/request['config']['checkpoint'];assert checksum(checkpoint)==report['checkpoint_sha256'];ex=FullExecutor(checkpoint,args.device);prior=np.load(HISTORY/'full-traces.npz');v=torch.tensor(prior['e0_search_program'],device=args.device);example=report['examples'][0];assert example['operation']=='R1';assert np.array_equal(np.array(example['query_x'])[0],np.array([62,99,27,60,34,77,71,60,91,98,4,24,78,14,30,66,28,49,50,91]))
 def step(state,values,skip_override=None):
  hidden=ex.d.positions(state@ex.d.embedding);control=(values@ex.d.control.embedding)[None,None].expand(len(state),1,-1)
  for layer in ex.d.transition:hidden=layer(hidden,memory=control)
  candidate=(ex.d.readout(hidden)/ex.d.config.temperature).softmax(-1);skip=values[0] if skip_override is None else skip_override
  return skip*state+(1-skip)*candidate,candidate
 def execute(x,values):
  states=[ex.state(x)];candidates=[]
  for value in values:
   state,candidate=step(states[-1],value);states.append(state);candidates.append(candidate)
  return torch.stack(states),torch.stack(candidates)
 original=np.array(example['query_x']);states,candidates=execute(original,v);torch.testing.assert_close(states,torch.tensor(prior['e0_search_states'],device=args.device),atol=2e-7,rtol=2e-6)
 program=Program(v[None].expand(3,-1,-1),torch.ones((3,4),device=args.device,dtype=torch.bool),'relaxed');official=ex.d(torch.tensor(original,device=args.device).long()+1,program).exp();torch.testing.assert_close(states[-1],official,atol=2e-7,rtol=2e-6)
 rng=np.random.default_rng(2026120316);sets={'iid':rng.integers(0,100,(1024,20)),'exclude53':rng.choice(np.delete(np.arange(100),53),size=(1024,20))};rows=[];arrays={'historical_states':states.cpu().numpy(),'historical_program':v.cpu().numpy(),'historical_input':original};statistics={}
 for distribution,x in sets.items():
  chunks=[execute(x[s:s+128],v) for s in range(0,len(x),128)];allstates=torch.cat([r[0] for r in chunks],1);allcandidates=torch.cat([r[1] for r in chunks],1);p=allstates[3];modal=p.argmax(-1);hard=ex.harden(p);mass=p.max(-1,keepdim=True).values;mask=hard.bool();groups={}
  for i,key in enumerate(map(tuple,modal.cpu().numpy())):groups.setdefault(key,[]).append(i)
  donors=np.arange(len(x))
  for ix in groups.values():donors[ix]=np.roll(ix,1)
  valid=donors!=np.arange(len(x));q=p[donors].masked_fill(mask,0);q=q/q.sum(-1,keepdim=True).clamp_min(1e-20);transplant=hard*mass+q*(1-mass)
  # Equal-mass uniform off-modal residual retains the same recipient modal category/probability.
  uniform=(1-hard)/100;uniform=hard*mass+uniform*(1-mass)
  background=F.one_hot(torch.tensor(54,device=ex.device),101);skip=float(v[2,0]);synthetic=background*(1-skip)+ex.state(x)*skip
  conditions={'native':p,'argmax_state':hard,'tail_shape_donor':transplant,'uniform_tail_same_mass':uniform,'zero_skip_fixed_control':allcandidates[2],'synthetic_skip_data':synthetic}
  target=np.roll(x,-1,axis=-1);donortarget=target[donors];arrays[f'{distribution}_input']=x;arrays[f'{distribution}_donors']=donors;arrays[f'{distribution}_valid_donors']=valid;arrays[f'{distribution}_states']=allstates.cpu().numpy();arrays[f'{distribution}_candidate3']=allcandidates[2].cpu().numpy()
  statistics[distribution]={'identical_modal_groups':len(groups),'eligible_donor_queries':int(valid.sum()),'all_positions_modal53_fraction':float((modal==54).all(-1).float().mean()),'mean_modal_probability':float(mass.mean()),'candidate3_all_modal53_fraction':float((allcandidates[2].argmax(-1)==54).all(-1).float().mean()),'candidate3_mean_probability53':float(allcandidates[2][:,:,54].mean()),'skip_gate':skip,'tail_shape_preserves_modal':bool(torch.equal(transplant.argmax(-1),modal)),'tail_shape_maxmass_error':float((transplant.max(-1,keepdim=True).values-mass).abs().max())}
  for condition,state in conditions.items():
   prediction=torch.cat([step(state[s:s+128],v[3])[0].argmax(-1) for s in range(0,len(x),128)]).cpu().numpy()-1;arrays[f'{distribution}_{condition}']=prediction;rows.append({'distribution':distribution,'condition':condition,'recipient_correct':int(np.all(prediction==target,-1).sum()),'donor_correct':int(np.all(prediction==donortarget,-1).sum()),'queries':len(x),'recipient_accuracy':score(prediction,target)['list_accuracy'],'recipient_position_accuracy':score(prediction,target)['token_accuracy'],'donor_accuracy':score(prediction,donortarget)['list_accuracy'],'donor_position_accuracy':score(prediction,donortarget)['token_accuracy']})
  hv=F.one_hot(v.argmax(-1),512).float();hardpred=torch.cat([execute(x[s:s+128],hv)[0][-1].argmax(-1) for s in range(0,len(x),128)]).cpu().numpy()-1;arrays[f'{distribution}_hard_program']=hardpred;rows.append({'distribution':distribution,'condition':'hard_program','recipient_correct':int(np.all(hardpred==target,-1).sum()),'donor_correct':int(np.all(hardpred==donortarget,-1).sum()),'queries':len(x),'recipient_accuracy':score(hardpred,target)['list_accuracy'],'recipient_position_accuracy':score(hardpred,target)['token_accuracy'],'donor_accuracy':score(hardpred,donortarget)['list_accuracy'],'donor_position_accuracy':score(hardpred,donortarget)['token_accuracy']})
 np.savez_compressed(args.output/'arrays.npz',**arrays);summary={'seed':2026120316,'historical_checkpoint_sha256':checksum(checkpoint),'historical_report_sha256':checksum(HISTORY/'report.json'),'historical_traces_sha256':checksum(HISTORY/'full-traces.npz'),'historical_replay_matches_all_states_and_official_forward':True,'fixed_programme_modal_ids':v.argmax(-1).cpu().tolist(),'statistics':statistics,'rows':rows,'weights_unchanged':module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash,'source_sha256':checksum(__file__),'scope':'Original soft searched programme, not the newer hard-program control-flag model. No query/original-input bypass; interventions change only state or slot3skip coefficient while preserving control embedding.'};write_json(args.output/'summary.json',summary);shutil.copy(__file__,args.output/'executed_source.py')
 plt=use_headless();fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True);conditions=list(conditions)+['hard_program']
 for ax,distribution in zip(axes,['iid','exclude53']):
  for j,key in enumerate(['recipient_accuracy','donor_accuracy']):
   vals=[next(r[key] for r in rows if r['distribution']==distribution and r['condition']==c)*100 for c in conditions];ax.bar(np.arange(len(vals))+(j-.5)*.35,vals,.35,label=key.replace('_accuracy',' output'))
  ax.set_title(distribution);ax.set_xticks(range(len(conditions)),[c.replace('_','\n') for c in conditions],fontsize=7);ax.set_ylim(0,105);ax.legend()
 axes[0].set_ylabel('Exact rotated-list agreement (%)');save_figure(fig,args.output/'tail-data',title='The original53trace stores query data in a skip-gated probability tail',data=rows);fig.savefig(args.output/'tail-data.png',bbox_inches='tight',dpi=200);plt.close(fig);print(json.dumps(summary))
if __name__=='__main__':main()
