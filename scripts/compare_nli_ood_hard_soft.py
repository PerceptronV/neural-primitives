"""Paired hard/soft comparison on both completed NLI search evaluations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    runs=[('warm100k',root/'runs/nli-gradient-search-20261103-v2/large'),
          ('cold63k',root/'runs/nli-best63k-gradient-search-20261117-v1/large')]
    report={'runs':{},'bootstrap_seed':20261203,'bootstrap_samples':10000,
            'scope':'same1000 OOD and200 ID episodes in each run, three queries per episode',
            'states':'soft in every condition; final query predictions always argmax',
            'hard_search':'argmax of support-selected soft programme; no hard-aware reselection',
            'limits':'single training seed; frozen historical data; probe uncertainty not training-seed uncertainty'}
    rows=[]
    previous_ids=None
    for rid,folder in runs:
        request=read(folder/'request.json')
        cfg=request['config']
        checkpoint=root/cfg['checkpoint']
        assert digest(checkpoint)==cfg['checkpoint_sha256']
        for name,sha in request['source_hashes'].items():
            assert digest(folder/'source'/name)==sha
        data=Path(request['data'])
        if not data.is_absolute():
            data=root/data
        assert digest(data/'manifest.json')==request['data_manifest_sha256']
        manifest=read(data/'manifest.json')
        arrays={}
        for part in ['test_id','test_ood']:
            for k in ['x','y']:
                name=f'{part}.{k}.npy'
                assert digest(data/name)==manifest['checksums'][name]
                arrays[part,k]=np.load(data/name,mmap_mode='r')
        records=read(folder/'records.json')
        tasks=request['tasks']
        assert len(records)==len(tasks)==1200
        identities=[(r['partition'],r['index']) for r in records]
        assert identities==[(r['partition'],r['index']) for r in tasks]
        assert len(set(identities))==1200
        if previous_ids is not None:
            assert identities==previous_ids
        previous_ids=identities
        hard={}
        baseline_files={}
        for part in ['test_id','test_ood']:
            if rid=='warm100k':
                path=root/f'runs/nli-paper-gumbel-20261103-v2/training/assessment/{part}-hard_code.npz'
                saved=np.load(path)
                hard[part]=saved['predictions']
            else:
                path=root/f'runs/nli-vocabulary-diagnostic-20261201-v1/compact-{part}.npz'
                saved=np.load(path)
                assert np.array_equal(saved['original_predictions'],saved['compact_predictions'])
                hard[part]=saved['original_predictions']
            assert np.array_equal(saved['ordered_episode_indices'],np.arange(10000))
            baseline_files[str(path)]=digest(path)
        conditions=['direct','hard_direct','prior','search','hard_search']
        collected={part:{c:[] for c in conditions} for part in ['test_id','test_ood']}
        predictions={part:{c:[] for c in conditions} for part in ['test_id','test_ood']}
        indices={p:[] for p in collected}
        confidence={p:[] for p in collected}
        for record in records:
            path=folder/record['array_file']
            assert digest(path)==record['files'][path.name]
            sample=np.load(path)
            p,i=record['partition'],record['index']
            for name in ['support','query']:
                sl=slice(0,3) if name=='support' else slice(3,None)
                for k in ['x','y']:
                    assert np.array_equal(sample[f'{name}_{k}'],arrays[p,k][i,sl].astype('int64')+1)
            target=sample['query_y']
            indices[p].append(i)
            for c in conditions:
                pred=hard[p][i] if c=='hard_direct' else sample[f'{c}_predictions']
                correct=(pred==target).all(-1)
                if c!='hard_direct':
                    assert int(correct.sum())==record['scores'][c]['correct']
                predictions[p][c].append(pred)
                collected[p][c].append(correct)
            confidence[p].append(sample['search_values'].max(-1).mean())
        result={'checkpoint_sha256':cfg['checkpoint_sha256'],'config':cfg,'baseline_files':baseline_files,
                'source_request_sha256':digest(folder/'request.json'),'partitions':{}}
        for p, values in collected.items():
            results={c:np.stack(v) for c,v in values.items()}
            n=len(indices[p])
            assert n==(1000 if p=='test_ood' else 200)
            partition={'episodes':n,'queries':n*3,'conditions':{},'paired':{}}
            for c,a in results.items():
                score={'correct':int(a.sum()),'accuracy':float(a.mean()),'all_three_queries_correct':int(a.all(-1).sum())}
                partition['conditions'][c]=score
                rows.append({'run':rid,'partition':p,'condition':c,'episodes':n,'queries':3*n,**score})
            for soft,hardname in [('direct','hard_direct'),('search','hard_search')]:
                a,b=results[soft],results[hardname]
                delta=b.mean(-1)-a.mean(-1)
                rng=np.random.default_rng(20261203)
                boot=np.concatenate([delta[rng.integers(0,n,size=(1000,n))].mean(-1) for _ in range(10)])
                partition['paired'][soft]={'hard_minus_soft_pp':float(delta.mean()*100),
                    'paired_episode_bootstrap95_pp':(np.quantile(boot,[.025,.975])*100).tolist(),
                    'soft_only_correct':int((a&~b).sum()),'hard_only_correct':int((b&~a).sum()),
                    'same_query_output_fraction':float((np.array(predictions[p][soft])==np.array(predictions[p][hardname])).all(-1).mean())}
            result['partitions'][p]=partition
            np.savez_compressed(out/f'{rid}-{p}.npz',indices=np.array(indices[p]),
                                **{f'{c}_correct':v for c,v in results.items()},
                                **{f'{c}_predictions':np.array(v) for c,v in predictions[p].items()},
                                search_mean_max_probability=np.array(confidence[p]))
        for row in read(folder/'summary.json')['rows']:
            assert result['partitions'][row['partition']]['conditions'][row['condition']]['correct']==row['correct']
        report['runs'][rid]=result
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'accuracy.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    checks={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    (out/'artifact-checksums.json').write_text(json.dumps(checks,indent=2)+'\n')
    for rid,r in report['runs'].items():
        print(rid,json.dumps(r['partitions'],indent=2))


if __name__=='__main__':
    main()
