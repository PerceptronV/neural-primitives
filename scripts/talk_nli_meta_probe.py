"""Short list-language acquisition diagnostic for the seven-minute presentation."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from experiments.nli_paper_control.model import make_pair, set_temperatures
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.models.symbolic.shared.consumers import CategoricalConsumer
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'runs/nli-paper-control-20261103-v1/dataset'
MODEL = ROOT/'runs/nli-4x512-gen01-int05-20261117-v1/training'

def main(seed, device, dest):
    dest.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    rng = np.random.default_rng(seed)
    cfg = json.loads((MODEL/'config.json').read_text())
    g, resident = make_pair(SymbolicConfig(**cfg['model']), cfg['annealing'])
    checkpoint = torch.load(MODEL/'best-id-diagnostic.pt', map_location='cpu', weights_only=False)
    for model, key in [(g,'producer'),(resident,'consumer')]:
        model.load_state_dict(checkpoint[key])
        assert module_hash(model) == checkpoint[key+'_hash']
        model.to(device).eval()
    set_temperatures(g, resident, cfg['annealing'], 63000)
    optimiser = torch.optim.Adam(g.parameters(), lr=1e-4)
    data = {part:[np.load(DATA/f'{part}.{side}.npy', mmap_mode='r') for side in ('x','y')]
            for part in ['train_fit','train_outer_query','val_id']}
    labels = np.load(DATA/'val_id.evaluator.npy')
    tasks = json.loads((DATA/'functions.evaluator.json').read_text())
    def batch(part, indices):
        return [torch.as_tensor(a[indices].astype('int64')+1,device=device) for a in data[part]]
    def programme(x,y):
        soft = g(x[:,:3], y[:,:3])
        hard = F.one_hot(soft.values.argmax(-1),512).to(soft.values)
        return Program(hard+(soft.values-soft.values.detach()), soft.mask, soft.channel, soft.diagnostics)
    def loss(reader, params, part):
        indices = rng.integers(len(data[part][0]), size=8)
        x,y = batch(part,indices)
        out = functional_call(reader,params,(x[:,3],programme(x,y)))
        return F.nll_loss(out.flatten(0,1),y[:,3].flatten())
    records, history = [], []
    for age in range(33):
        if age in (0,8,16,32):
            with torch.no_grad():
                for fid in np.unique(labels):
                    ix = np.flatnonzero(labels==fid)[:32]
                    x,y = batch('val_id',ix)
                    z = programme(x,y)
                    codes = [tuple(row) for row in z.values.argmax(-1).tolist()]
                    mode,count = Counter(codes).most_common(1)[0]
                    pred = resident(x[:,3],z).argmax(-1)
                    records.append(dict(age=age,task=tasks[int(fid)]['witness'],id=int(fid),modal_code=mode,count=count,codes=codes,correct=int((pred==y[:,3]).all(1).sum()),records=len(ix)))
            (dest/'results.json').write_text(json.dumps(records))
        if age==32:
            break
        reader = CategoricalConsumer(resident.config).to(device).eval()
        params = dict(reader.named_parameters())
        with sdpa_kernel(SDPBackend.MATH):
            for _ in range(4):
                objective=loss(reader,params,'train_fit')
                grads=torch.autograd.grad(objective,tuple(params.values()),create_graph=True)
                params={k:v-.01*dv for (k,v),dv in zip(params.items(),grads)}
            query_loss=loss(reader,params,'train_outer_query')
            optimiser.zero_grad(set_to_none=True)
            query_loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(g.parameters(),1,error_if_nonfinite=True)
        optimiser.step()
        history.append(dict(episode=age+1,loss=float(query_loss.detach()),gradient=float(norm)))
    assert module_hash(resident)==checkpoint['consumer_hash']
    (dest/'summary.json').write_text(json.dumps(dict(seed=seed,history=history,initial_generator=checkpoint['producer_hash'],resident=checkpoint['consumer_hash'],final_generator=module_hash(g),source_checkpoint=str(MODEL/'best-id-diagnostic.pt'))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('device');p.add_argument('dest',type=Path);args=p.parse_args()
    main(args.seed,args.device,args.dest)
