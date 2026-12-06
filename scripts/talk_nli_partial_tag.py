"""Localise token 56's control signal by tagging only part of each list."""
import json
import numpy as np
import torch
from primitive_semantics_nli import ROOT, Executor
from language_regularisation.common.provenance import module_hash

@torch.inference_mode()
def main():
    out = ROOT/'runs/seven-minute-partial-tag-20261203-v1'
    out.mkdir(exist_ok=False)
    rng = np.random.default_rng(2026120372)
    x = rng.integers(100,size=(1024,20))
    rank = rng.random(x.shape).argsort(axis=1).argsort(axis=1)
    add, rotate = (x+5)%100, np.roll(x,-2,axis=1)
    eps = json.loads((ROOT/'runs/primitive-semantics-flag-20261203-v1/summary.json').read_text())['calibrated_epsilon']
    reader = Executor('cuda:0')
    torch.backends.cuda.matmul.allow_tf32=False
    metrics=[]; arrays=dict(x=x,rank=rank)
    for n in [0,1,5,10,15,19,20]:
        tag=rank<n
        predictions=[]
        for i in range(0,len(x),128):
            state=reader.state(x[i:i+128])
            mass=torch.as_tensor(tag[i:i+128],device=reader.device,dtype=state.dtype)*eps
            state=state*(1-mass[:,:,None]);state[:,:,4]+=mass
            assert torch.equal(state.argmax(-1),reader.state(x[i:i+128]).argmax(-1))
            predictions.append(reader.step(state,56).argmax(-1).cpu().numpy()-1)
        y=np.concatenate(predictions)
        arrays[str(n)] = y
        mask=add!=rotate
        for tagged in (False,True):
            m=mask & (tag==tagged)
            if m.any():
                metrics.append(dict(tagged_count=n,at_tagged_position=tagged,n=int(m.sum()),rotate=int(((y==rotate)&m).sum()),add=int(((y==add)&m).sum())))
    assert reader.hash==module_hash(reader.d)
    np.savez_compressed(out/'predictions.npz',**arrays)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(metrics)
if __name__=='__main__':
    main()
