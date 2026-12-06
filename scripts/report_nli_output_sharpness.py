"""Summarise fixed-code interpreter sharpness without re-running models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    assert json.loads((root/'status.json').read_text())['status']=='complete'
    request=json.loads((root/'request.json').read_text())
    rows=[]
    results={}
    for rid in request['run_ids']:
        data=json.loads((root/rid/'summary.json').read_text())
        assert hashlib.sha256((root/rid/'positions.npz').read_bytes()).hexdigest()==data['positions_sha256']
        saved=np.load(root/rid/'positions.npz')
        result={}
        for condition in ['soft_T1','soft_T05','hard_states']:
            rr=[r for r in data['rows'] if r['condition']==condition]
            adj=[r['adjacent'] for r in rr if 'adjacent' in r]
            count=sum(r['changed_positions'] for r in adj)
            result[condition]={'mean_late_list_consistency':float(np.mean([r['whole_list_agreement'] for r in adj])),
                'mean_late_position_consistency':float(np.mean([r['position_agreement'] for r in adj])),
                'mean_late_JS_bits':float(np.mean([r['mean_JS_bits'] for r in adj])),
                'fraction_changes_confident_at_both':sum(r['changed_positions']*(r['fraction_changes_confident_at_both'] or 0) for r in adj)/count if count else None,
                'native_output_stats':{str(r['step']):r['strata']['native_programmes'] for r in rr},
                'shared_bank_output_stats':{str(r['step']):r['strata']['shared_bank'] for r in rr},
                'intermediate_non_skip_stats':{str(r['step']):r.get('intermediate_non_skip_positions') for r in rr}}
            for r in rr:
                for stratum,stats in r['strata'].items():
                    rows.append({'run':rid,'condition':condition,'step':r['step'],'stratum':stratum,
                                 **stats,**{k:(r.get('adjacent') or {}).get(k) for k in
                                     ['whole_list_agreement','position_agreement','mean_JS_bits','fraction_changes_confident_at_both']}})
        # Different execution modes may agree across time yet implement different functions.
        soft=saved['soft_T1_predictions']
        result['mode_agreement_with_soft_T1']={name:((saved[f'{name}_predictions']==soft).all(-1).mean(-1)).tolist()
                                              for name in ['soft_T05','hard_states']}
        results[rid]=result
    with (root/'sharpness.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={'runs':results,'scope':'same fixed banks as prior retrospective;70,80,90,100k;7 completed soft-Gumbel runs',
             'hard_state_confidence_is_imposed':'Do not interpret projected one-hot confidence as learned certainty',
             'positions':'probability over101 integer-value categories including padding;20 positions per list',
             'uncertainty':'finite512-specification training probes; one training seed; no held-out validation claim'}
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (root/'report-source.py').write_bytes(Path(__file__).read_bytes())
    checks={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and p.name!='artifact-checksums.json'}
    (root/'artifact-checksums.json').write_text(json.dumps(checks,indent=2)+'\n')
    for rid,r in results.items():
        print(rid)
        for cond,v in r.items():
            if cond=='mode_agreement_with_soft_T1':
                print(cond,v)
                continue
            print(cond,'late list/position/js/confidentchanges',*[round(v[k],4) if v[k] is not None else None for k in
                 ['mean_late_list_consistency','mean_late_position_consistency','mean_late_JS_bits','fraction_changes_confident_at_both']])
            if cond!='hard_states':
                for step in ['70000','100000']:
                    p=v['native_output_stats'][step]
                    print('native',step,{k:round(p[k],4) for k in ['mean_max_p','median_max_p','fraction_max_p_ge_09','mean_margin','fraction_margin_lt_01','mean_entropy_bits']})


if __name__=='__main__':
    main()
