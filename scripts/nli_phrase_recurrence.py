"""Fit independent compression dictionaries and test whole-list behavioural recurrence."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.model import make_pair, set_temperatures
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.models.symbolic import SymbolicConfig
from nli_minimum_encoded_length import fit, evaluate
from nli_phrase_replicates import OLD, SCHEDULES, checkpoint

DATA = OLD/'nli-paper-control-20261103-v1/dataset'
CALIBRATION = OLD/'nli-vocabulary-diagnostic-20261201-v1/codes.npz'
BANKS = ('selection', 'confirmation', 'binary')
N = 1024
MIN_MATCHES = 973  # ceil(0.95 * 1024)


def read(path):
    return json.loads(path.read_text())


def save_csv(path, fields, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def input_banks(out):
    rng = np.random.default_rng(2026120403)
    banks = {k:rng.integers(0,100,(N,20),dtype=np.int64) for k in BANKS[:2]}
    banks['binary'] = rng.choice([0,99],size=(N,20))
    path = out/'probe-inputs.npz'
    if path.exists():
        with np.load(path) as saved:
            assert all(np.array_equal(banks[k],saved[k]) for k in BANKS)
    else:
        np.savez_compressed(path, **banks)
    return banks


@torch.inference_mode()
def measure(out, name, seed, banks, *, checkpoint_path=None, expected_update=60000):
    cell = f'{name}_s{seed}'
    dest = out/'probes'/cell
    dest.mkdir(exist_ok=True, parents=True)
    path = checkpoint(out,name,seed) if checkpoint_path is None else checkpoint_path
    state = torch.load(path,map_location='cpu',weights_only=False)
    config = state['config']
    _,g_end,d_end = SCHEDULES[name]
    assert (config['seed'], state['update']) == (seed,expected_update)
    schedule = config['annealing']
    assert schedule['steps'] == 100000 and schedule['producer']['end']==g_end and schedule['interpreter']['end']==d_end
    assert state['data_manifest_sha256'] == checksum(DATA/'manifest.json')
    g,d = make_pair(SymbolicConfig(**state['model_config']),schedule)
    for module,key in [(g,'producer'),(d,'consumer')]:
        module.load_state_dict(state[key])
        assert module_hash(module)==state[key+'_hash']
        module.eval()
    assert set_temperatures(g,d,schedule,expected_update)==state['runtime_temperatures']
    with np.load(CALIBRATION) as archive:
        ix=archive['calibration_indices']
    assert len(ix)==len(np.unique(ix))==10000
    x,y = [np.load(DATA/f'train_fit.{k}.npy',mmap_mode='r') for k in ('x','y')]
    codes=[]
    for start in range(0,len(ix),128):
        batch=[torch.from_numpy(a[ix[start:start+128],:3]).long()+1 for a in (x,y)]
        codes.append(g(*batch).values.argmax(-1).numpy())
    codes=np.concatenate(codes)
    np.savez_compressed(dest/'training-codes.npz', indices=ix,codes=codes)
    stripped=[tuple(int(t) for t in row if t!=0) for row in codes]
    codec,opt,gap=fit(Counter(stripped),8)
    stats=evaluate(codec,stripped)
    assert stats['encoded_entries']==opt and gap==0
    (dest/'dictionary.json').write_bytes(codec.dumps())
    # A checkpoint that emits only skip has no entries after removing skips.
    phrases=codec.phrases
    inputs=torch.from_numpy(np.concatenate(list(banks.values())))+1
    outputs=[]
    for phrase in phrases:
        fragments=[]
        for xx in inputs.split(128):
            ids=torch.tensor(phrase).expand(len(xx),-1)
            prog=Program(F.one_hot(ids,512).float(), torch.ones_like(ids,dtype=torch.bool),'relaxed')
            fragments.append(d(xx,prog).argmax(-1).numpy().astype(np.int16)-1)
        outputs.append(np.concatenate(fragments).reshape(len(BANKS),N,20))
    pred=np.stack(outputs) if outputs else np.empty((0,3,N,20),dtype=np.int16)
    np.savez_compressed(dest/'outputs.npz', outputs=pred)
    report=dict(cell=cell,seed=seed,schedule=name,step=expected_update,checkpoint=str(path),sha256=checksum(path),
                generator_hash=state['producer_hash'],interpreter_hash=state['consumer_hash'],
                temperatures=state['runtime_temperatures'], fit_gap=gap, stats=stats, phrases=phrases,
                distinct_codes=len(Counter(stripped)),calibration_sha256=checksum(CALIBRATION),
                code_archive_sha256=checksum(dest/'training-codes.npz'),probe_archive_sha256=checksum(dest/'outputs.npz'))
    write_json(dest/'summary.json',report)
    print(cell,len(phrases),sum(len(p)>1 for p in phrases),stats['mean_entries'],flush=True)


def whole_list_scores(left,right):
    # One integer count per entry pair and bank; every list position must agree.
    result=np.empty((len(left),len(right),len(BANKS)),dtype=np.int16)
    for i,outputs in enumerate(left):
        result[i]=(right==outputs).all(axis=-1).sum(axis=-1)
    return result


def annotate(pred, banks):
    # Descriptive names assigned after matching; unused by compression and search.
    x=banks['selection']
    transforms={'identity':x,'reverse':x[:,::-1], 'swap adjacent pairs':x.reshape(N,10,2)[:,:,::-1].reshape(N,20),
                'even then odd':x[:,[ *range(0,20,2), *range(1,20,2)]]}
    transforms.update({f'rotate left {k}':np.roll(x,-k,axis=1) for k in range(1,20)})
    for label, transformed in transforms.items():
        diffs=(pred[0]-transformed)%100
        common=Counter(diffs[:,0].tolist()).most_common(1)[0][0]
        if (diffs==common).all(-1).sum() >= MIN_MATCHES:
            if not common:
                return label
            return f'add {common}' if label=='identity' else f'{label}, add {common}'
    return 'unclassified'


def group_matches(groups, scores, eligible, binary=False):
    # Find a complete cross-model match for each anchor phrase, enforcing all
    # pairwise comparisons. A chain of near neighbours is insufficient.
    anchor=groups[0]
    witnesses=[]
    for first in eligible[anchor]:
        def extend(chosen, rest):
            if not rest:
                return chosen
            possible={}
            for name in rest:
                possible[name]=[j for j in eligible[name] if all(
                    np.min(scores[other,name][i,j,:3 if binary else 2])>=MIN_MATCHES
                    for other,i in chosen.items())]
            name=min(possible,key=lambda key:len(possible[key]))
            for j in possible[name]:
                found=extend({**chosen,name:j},[k for k in rest if k!=name])
                if found:
                    return found
            return None
        found=extend({anchor:first},groups[1:])
        if found:
            witnesses.append(found)
    return witnesses


def summarize(out, cells, prefix, banks):
    dest=out/prefix
    dest.mkdir(exist_ok=True)
    entries={}; predictions={}; selected={}; all_entries={}
    for cell in cells:
        p=out/'probes'/cell
        info=read(p/'summary.json')
        with np.load(p/'outputs.npz') as saved:
            pred=predictions[cell]=saved['outputs']
        entries[cell]=[dict(phrase=tuple(phrase), label=annotate(y,banks), unique_outputs=len(np.unique(y[1],axis=0)))
                       for phrase,y in zip(info['phrases'],pred,strict=True)]
        all_entries[cell]=list(range(len(entries[cell])))
        selected[cell]=[i for i,e in enumerate(entries[cell]) if len(e['phrase'])>1]
    scores={}; coverage=[]; matrix=[]; best=[]
    for a,b in combinations(cells,2):
        v=whole_list_scores(predictions[a],predictions[b])
        scores[a,b]=v; scores[b,a]=v.transpose(1,0,2)
        for i,e in enumerate(entries[a]):
            for j,f in enumerate(entries[b]):
                matrix.append(dict(a=a,phrase_a=e['phrase'],b=b,phrase_b=f['phrase'],
                                   **dict(zip(BANKS,v[i,j].tolist()))))
    for a in cells:
        for b in cells:
            if a==b:
                continue
            for mode,targets in [('macro',selected[b]),('any',all_entries[b])]:
                counts=[0,0]
                for i in selected[a]:
                    rank=max(targets,key=lambda j:int(scores[a,b][i,j,0]),default=None)
                    hit_counts=scores[a,b][i,rank].tolist() if rank is not None else [0]*3
                    ok=min(hit_counts[:2])>=MIN_MATCHES
                    counts[0]+=ok; counts[1]+=ok and hit_counts[2]>=MIN_MATCHES
                    best.append(dict(a=a,phrase_a=entries[a][i]['phrase'],b=b,target_type=mode,
                                     phrase_b=entries[b][rank]['phrase'] if rank is not None else '',
                                     label_a=entries[a][i]['label'],**dict(zip(BANKS,hit_counts))))
                coverage.append(dict(a=a,b=b,search=mode,phrases=len(selected[a]),matched=counts[0],binary_robust=counts[1]))
    save_csv(dest/'all-agreement-counts.csv',['a','phrase_a','b','phrase_b',*BANKS],matrix)
    save_csv(dest/'selected-counterparts.csv',['a','phrase_a','b','target_type','phrase_b','label_a',*BANKS],best)
    save_csv(dest/'coverage.csv',['a','b','search','phrases','matched','binary_robust'],coverage)
    groups={'all':cells}
    for schedule in SCHEDULES:
        group=[c for c in cells if c.rsplit('_s',1)[0]==schedule]
        if len(group)==3:
            groups[schedule]=group
    for seed in range(3):
        group=[c for c in cells if c.endswith(f'_s{seed}')]
        if len(group)==4:
            groups[f'seed{seed}_across_schedules']=group
    results={}
    for name,group in groups.items():
        results[name]=dict(cells=group,anchor=group[0],anchor_macros=len(selected[group[0]]))
        for binary in [False,True]:
            hits=group_matches(group,scores,selected,binary=binary)
            results[name]['including_binary' if binary else 'uniform']=[
                {c:entries[c][i] for c,i in h.items()} for h in hits]
    write_json(dest/'results.json',dict(models=entries,groups=results,threshold=MIN_MATCHES,lists=N))
    plt=use_headless()
    fig,ax=plt.subplots(figsize=(max(7,len(cells)*.78),max(5,len(cells)*.64)))
    img=np.full((len(cells),len(cells)),np.nan)
    for r in coverage:
        if r['search']=='macro' and r['phrases']:
            img[cells.index(r['a']),cells.index(r['b'])]=100*r['matched']/r['phrases']
    im=ax.imshow(img,vmin=0,vmax=100,cmap='Blues')
    ax.set_xticks(range(len(cells)),cells,rotation=45,ha='right')
    ax.set_yticks(range(len(cells)),cells)
    ax.set_xlabel('Counterpart library');ax.set_ylabel('Source library');ax.grid(False)
    for i,j in np.argwhere(np.isfinite(img)):
        ax.text(j,i,f'{img[i,j]:.0f}',ha='center',va='center',color='white' if img[i,j]>55 else 'black',fontsize=8)
    fig.colorbar(im,ax=ax,label='Source phrases with a confirmed counterpart (%)')
    fig.tight_layout()
    save_figure(fig,dest/'phrase-coverage.pdf',title='Behavioural coverage of compression-selected phrases',
                data=coverage,close=True)


def run(out, follow):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    banks=input_banks(out)
    while True:
        cells=[]
        for schedule in SCHEDULES:
            for seed in range(3):
                path=checkpoint(out,schedule,seed)
                cell=f'{schedule}_s{seed}'
                if not path.is_file():
                    continue
                if not (out/'probes'/cell/'summary.json').exists():
                    measure(out,schedule,seed,banks)
                cells.append(cell)
        if len(cells)>=2:
            folder='final' if len(cells)==12 else f'interim-{len(cells):02d}'
            if not (out/folder/'phrase-coverage.titled.pdf').exists():
                summarize(out,cells,folder,banks)
        write_json(out/'analysis-status.json',dict(completed_cells=cells,phase='complete' if len(cells)==12 else 'waiting'))
        if len(cells)==12 or not follow:
            return
        if (out/'training-failure.json').exists():
            raise RuntimeError('Training queue recorded a failure')
        time.sleep(60)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    try:
        run(args.out.resolve(),args.follow)
    except BaseException as error:
        write_json(args.out/'analysis-failure.json',dict(error=repr(error)))
        raise
