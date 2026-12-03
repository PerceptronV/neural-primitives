"""Fresh-input causal tests for the independently discovered repeated arithmetic token."""
import json
import shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from primitive_semantics_replication import FullExecutor
from primitive_semantics_nli import ROOT, score
from language_regularisation.common.provenance import write_json, module_hash
from experiments.nli_paper_control.data import checksum

OUT = ROOT / 'runs/primitive-semantics-seed1-fractional-20261203-v1'
SOURCE = ROOT / 'runs/primitive-semantics-seed1-semantics-20261203-v2'
OUT.mkdir(exist_ok=False)
request = json.loads((SOURCE / 'request.json').read_text())
conditions = ['native', 'hard', 'offset2_3_only', 'equal_mixture', 'global_mixture',
              'value_kernel', 'hard_value_kernel', 'linear_kernel_twice']
write_json(OUT / 'request.json', {
    'checkpoint': request['checkpoint'], 'checkpoint_sha256': request['checkpoint_sha256'],
    'seed': 2026120321, 'token': 31, 'target_offset': 5, 'conditions': conditions,
    'calibration': 'Existing256 calibration lists, prefix31 states only. No suffix or fresh-test outputs fit the kernel or mixture weight.',
    'selection': 'Posthoc discovery in the previous seed1 probe bank; these interventions are fixed before fresh-bank execution.',
    'linear_control': 'Apply the empirical pointwise one-step kernel twice linearly; this is a hypothesis control, not the nonlinear neural interpreter.',
    'source_sha256': checksum(__file__),
    'executor_source_sha256': checksum(Path(__file__).with_name('primitive_semantics_replication.py'))})
shutil.copy(__file__, OUT / 'executed_source.py')
torch.set_num_threads(2)
torch.set_grad_enabled(False)
ex = FullExecutor(Path(request['checkpoint']), 'cuda:0')
cal = np.load(SOURCE / 'inputs.npz')['calibration']
qcal = torch.cat([ex.step(ex.state(cal[s:s+128]), 31) for s in range(0,len(cal),128)])
calx = torch.tensor(cal,device=ex.device)
idx2,idx3 = ((calx+2)%100+1),((calx+3)%100+1)
p2 = qcal.gather(-1,idx2[...,None]).squeeze(-1)
p3 = qcal.gather(-1,idx3[...,None]).squeeze(-1)
weight = float(p2.sum()/(p2+p3).sum())
kernel = torch.zeros((101,101),device=ex.device)
kernel[0,0] = 1
counts = []
for value in range(100):
    selected = qcal[calx==value]
    assert len(selected)>0
    kernel[value+1] = selected.mean(0)
    counts.append(len(selected))
linear_twice = kernel @ kernel
write_json(OUT/'calibration.json', {
    'global_offset2_weight': weight, 'mean_offset2_mass': float(p2.mean()),
    'mean_offset3_mass': float(p3.mean()), 'mean_other_mass': float((1-p2-p3).mean()),
    'minimum_offset2_3_mass': float((p2+p3).min()),
    'mean_max_probability': float(qcal.max(-1).values.mean()),
    'per_value_counts': counts,
    'mean_L1_from_value_kernel': float((qcal-kernel[calx+1]).abs().sum(-1).mean())})
rng = np.random.default_rng(2026120321)
sets = {'iid': rng.integers(0,100,(1024,20)),
        'binary': rng.choice([0,99],size=(256,20)),
        'constants': np.repeat(np.arange(100)[:,None],20,axis=1)}
arrays = {'calibration_input':cal,'calibration_state':qcal.cpu().numpy(),
          'value_kernel':kernel.cpu().numpy()}
rows=[]
for distribution,x in sets.items():
    arrays[f'input_{distribution}']=x
    outputs={c:[] for c in conditions};modal_counts={c:0 for c in conditions if c!='linear_kernel_twice'}
    prefix=[]
    for start in range(0,len(x),128):
        part=x[start:start+128];xt=torch.tensor(part,device=ex.device)
        native=ex.step(ex.state(part),31);prefix.append(native.cpu().numpy())
        a=F.one_hot((xt+2)%100+1,101).float();b=F.one_hot((xt+3)%100+1,101).float()
        truncated=native*(a+b);truncated=truncated/truncated.sum(-1,keepdim=True)
        states={'native':native,'hard':ex.harden(native),'offset2_3_only':truncated,
                'equal_mixture':.5*(a+b),'global_mixture':weight*a+(1-weight)*b,
                'value_kernel':kernel[xt+1],'hard_value_kernel':ex.harden(kernel[xt+1])}
        for condition,state in states.items():
            modal_counts[condition]+=int((state.argmax(-1)==native.argmax(-1)).all(-1).sum())
            outputs[condition].append(ex.step(state,31).argmax(-1).cpu().numpy()-1)
        outputs['linear_kernel_twice'].append(linear_twice[xt+1].argmax(-1).cpu().numpy()-1)
    arrays[f'prefix_state_{distribution}']=np.concatenate(prefix)
    for condition,pieces in outputs.items():
        prediction=np.concatenate(pieces);arrays[f'{distribution}_{condition}']=prediction
        rows.append({'distribution':distribution,'condition':condition,
                     'modal_prefix_preservation':modal_counts.get(condition,0)/len(x) if condition in modal_counts else None,
                     **score(prediction,(x+5)%100)})
np.savez_compressed(OUT/'arrays.npz',**arrays)
write_json(OUT/'summary.json',{'rows':rows,'weights_unchanged':module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash})
print(json.dumps(rows))
