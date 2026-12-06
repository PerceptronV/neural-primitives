"""Rescore retained arithmetic outputs and distinguish neural execution from linear blur."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from primitive_semantics_replication import FullExecutor
from primitive_semantics_nli import ROOT
from language_regularisation.common.provenance import write_json,module_hash
from language_regularisation.analysis.figures import save_figure,use_headless
from experiments.nli_paper_control.data import checksum

out=ROOT/'runs/primitive-semantics-seed1-fractional-20261203-v1'
request=json.loads((out/'request.json').read_text());original=json.loads((out/'summary.json').read_text())['rows'];cal=json.loads((out/'calibration.json').read_text());arrays=np.load(out/'arrays.npz')
torch.set_num_threads(2);torch.set_grad_enabled(False);ex=FullExecutor(Path(request['checkpoint']),'cuda:0');kernel=torch.tensor(arrays['value_kernel'],device=ex.device);linear=kernel@kernel;weight=cal['global_offset2_weight'];rows=[];probabilities={}
for distribution in ['iid','binary','constants']:
 x=arrays[f'input_{distribution}'];prefix=arrays[f'prefix_state_{distribution}'];outputs={c:[] for c in request['conditions']+['analytic_equal_blur_twice']}
 for start in range(0,len(x),128):
  xt=torch.tensor(x[start:start+128],device=ex.device);native=torch.tensor(prefix[start:start+128],device=ex.device);a=F.one_hot((xt+2)%100+1,101).float();b=F.one_hot((xt+3)%100+1,101).float();truncated=native*(a+b);truncated=truncated/truncated.sum(-1,keepdim=True)
  states={'native':native,'hard':ex.harden(native),'offset2_3_only':truncated,'equal_mixture':.5*(a+b),'global_mixture':weight*a+(1-weight)*b,'value_kernel':kernel[xt+1],'hard_value_kernel':ex.harden(kernel[xt+1])}
  for condition,state in states.items():outputs[condition].append(ex.step(state,31).cpu().numpy())
  outputs['linear_kernel_twice'].append(linear[xt+1].cpu().numpy())
  blur=.25*F.one_hot((xt+4)%100+1,101)+.5*F.one_hot((xt+5)%100+1,101)+.25*F.one_hot((xt+6)%100+1,101);outputs['analytic_equal_blur_twice'].append(blur.cpu().numpy())
 target=(x+5)%100
 for condition,pieces in outputs.items():
  p=np.concatenate(pieces);prediction=p.argmax(-1)-1;correct=int(np.all(prediction==target,-1).sum());token=float((prediction==target).mean());true=np.take_along_axis(p,(target+1)[...,None],-1)[...,0]
  if condition!='analytic_equal_blur_twice':
   np.testing.assert_array_equal(prediction,arrays[f'{distribution}_{condition}'])
   saved=next(r for r in original if r['distribution']==distribution and r['condition']==condition);assert correct==round(saved['list_accuracy']*len(x));assert abs(token-saved['token_accuracy'])<1e-12
  probabilities[f'{distribution}_{condition}']=p
  rows.append({'distribution':distribution,'condition':condition,'correct':correct,'lists':len(x),'list_accuracy':correct/len(x),'token_accuracy':token,'mean_target_probability':float(true.mean()),'nll_per_position':float(-np.log(np.maximum(true,1e-9)).mean()),'mean_entropy_nats':float(-(p*np.log(np.maximum(p,1e-9))).sum(-1).mean())})
np.savez_compressed(out/'final-probabilities.npz',**probabilities)
write_json(out/'independent-audit.json',{'rows':rows,'saved_prediction_checks':24,'all_saved_predictions_identical':True,'weights_unchanged':module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash,'source_sha256':checksum(__file__),'original_arrays_sha256':checksum(out/'arrays.npz'),'analytic_control':'Independent50:50 increments2/3 applied twice yield .25/.5/.25 mass on increments4/5/6. Argmax solves increment5 with target probability.5 and NLLln2; this is not the observed learned kernel.'})
plt=use_headless();fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True);order=request['conditions']+['analytic_equal_blur_twice'];labels=['Native31,31','Hard intermediate','Retain only offsets2/3','Fixed50:50 intermediate','Calibrated global mixture','Per-value soft kernel','Per-value hard kernel','Learned kernel, linear twice','Ideal50:50 blur, linear twice']
for ax,key,title in zip(axes,['list_accuracy','mean_target_probability'],['Exact-list agreement (%)','Mean target-value probability (%)']):
 values=[100*next(r[key] for r in rows if r['distribution']=='iid' and r['condition']==c) for c in order];ax.barh(range(len(order)),values,color=['#397aa6']*8+['#777777']);ax.set_yticks(range(len(order)),labels,fontsize=9);ax.set_xlim(0,110);ax.set_xlabel(title);ax.grid(axis='y',visible=False)
 for i,v in enumerate(values):ax.text(v+1,i,f'{v:.1f}',va='center',fontsize=8)
axes[0].invert_yaxis();save_figure(fig,out/'fractional-protocol',title='Independent seed: soft arithmetic execution differs from a hard intermediate or a linear blur',data=rows);fig.savefig(out/'fractional-protocol.png',dpi=200,bbox_inches='tight');plt.close(fig)
print(json.dumps([r for r in rows if r['distribution']=='iid']))
