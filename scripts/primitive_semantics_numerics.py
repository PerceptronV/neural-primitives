"""Audit broadcast-control versus official-control execution precision."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from primitive_semantics_replication import FullExecutor
from primitive_semantics_nli import ROOT
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import write_json
from experiments.nli_paper_control.data import checksum

out=ROOT/'runs/primitive-semantics-seed1-numerics-20261203-v1';out.mkdir(exist_ok=False)
source=ROOT/'runs/primitive-semantics-seed1-semantics-20261203-v1'
request=json.loads((source/'request.json').read_text());x=np.load(source/'inputs.npz')['calibration'][:8];codes=request['unlabelled_library']
torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
rows=[]
for device,dtype in [('cuda:0',torch.float32),('cpu',torch.float64)]:
 ex=FullExecutor(Path(request['checkpoint']),device);ex.d=ex.d.to(dtype);ex.dtype=dtype
 for code in codes:
  ids=torch.tensor([code or [0]],device=device).expand(len(x),-1);values=F.one_hot(ids,512).to(dtype);programme=Program(values,torch.ones(values.shape[:2],device=device,dtype=torch.bool),'relaxed');official=ex.d(torch.tensor(x,device=device).long()+1,programme).exp()
  for mode in ['expanded','contiguous','dense_official']:
   state=ex.state(x)
   for token in code:
    if token==0:continue
    hidden=ex.d.positions(state@ex.d.embedding)
    control=ex.d.control.embedding[token][None,None].expand(len(state),1,-1)
    if mode=='contiguous':control=control.contiguous()
    elif mode=='dense_official':control=ex.d.control(F.one_hot(torch.full((len(state),),token,device=device),512).to(dtype))[:,None,:]
    for layer in ex.d.transition:hidden=layer(hidden,memory=control)
    state=(ex.d.readout(hidden)/ex.d.config.temperature).softmax(-1)
   state=state.clamp_min(1e-9);difference=(state-official).abs();index=np.unravel_index(int(difference.argmax()),difference.shape);row={'device':device,'dtype':str(dtype),'mode':mode,'code':code,'max_abs_difference':float(difference.max()),'max_location':list(map(int,index)),'official_probability_at_max':float(official[index]),'diagnostic_probability_at_max':float(state[index]),'argmax_disagreements':int((state.argmax(-1)!=official.argmax(-1)).sum()),'old_tolerance_violations':int((~torch.isclose(official,state,atol=2e-7,rtol=2e-6)).sum()),'minimum_official_argmax_margin':float((official.topk(2,dim=-1).values[...,0]-official.topk(2,dim=-1).values[...,1]).min())};rows.append(row)
write_json(out/'summary.json',{'checkpoint_sha256':request['checkpoint_sha256'],'source_sha256':checksum(__file__),'inputs':'The same first8 calibration inputs used by the failed verifier; all23 unlabelled training-library codes. No held-out outcomes used.','rows':rows})
for device,dtype in [('cuda:0',torch.float32),('cpu',torch.float64)]:
 for mode in ['expanded','contiguous','dense_official']:
  r=[q for q in rows if q['device']==device and q['mode']==mode];print(device,mode,'max',max(q['max_abs_difference'] for q in r),'argmax',sum(q['argmax_disagreements'] for q in r),'tolviolations',sum(q['old_tolerance_violations'] for q in r),flush=True)
