"""Independent NumPy rescoring and exhaustive segmentation audit of boundary discovery."""
import json
from pathlib import Path
import numpy as np
from primitive_semantics_nli import ROOT
from language_regularisation.common.provenance import write_json
from language_regularisation.analysis.figures import save_figure,use_headless
from experiments.nli_paper_control.data import checksum

out=ROOT/'runs/primitive-semantics-boundary-discovery-20261203-v1'
request=json.loads((out/'request.json').read_text());report={};figure_rows=[];checks=0

def all_segmentations(code,dictionary):
    if not code:return [()]
    return [(p,)+rest for p in dictionary if code[:len(p)]==p
            for rest in all_segmentations(code[len(p):],dictionary)]

for name,meta in request['models'].items():
    directory=out/name;summary=json.loads((directory/'summary.json').read_text());phases={k:json.loads((directory/f'{k}.json').read_text()) for k in ['calibration','heldout']};safe=set()
    for phase,rows in phases.items():
        assert len(rows)==len(meta['candidates'])
        for index,row in enumerate(rows):
            assert row['code']==meta['candidates'][index]
            a=np.load(directory/f'{phase}-{index:03d}.npz');native,hard=a['native'],a['hard'];exact=np.all(native==hard,-1);checks+=1
            assert native.shape[:2]==(len(meta['continuations']),256 if phase=='calibration' else 1024)
            assert int(exact.sum())==row['agreement_count'] and exact.size==row['comparisons']
            assert abs(float(exact.mean())-row['mean_exact_agreement'])<1e-12
            assert abs(float(exact.mean(-1).min())-row['worst_continuation_exact_agreement'])<1e-12
            assert abs(float((native==hard).mean())-row['token_agreement'])<1e-12
            assert exact.sum(-1).tolist()==row['continuation_agreement_counts']
            if phase=='calibration':
                decision=int(exact.sum())*100>=99*exact.size
                assert decision==row['safe']
                if decision:safe.add(tuple(row['code']))
            else:assert row['calibration_safe']==(tuple(row['code']) in safe)
    dictionary=tuple(tuple(p) for p in summary['dictionary'])
    expected={p for p in safe if not any(p[:i] in safe and p[i:] in safe for i in range(1,len(p)))}
    assert set(dictionary)==expected
    arrays=np.load(directory/'segmentation-predictions.npz');covered=0;nontrivial=0;nontrivial_inputs=0;nontrivial_agreement=0;code_results={}
    for index,row in enumerate(summary['segmentation']):
        code=tuple(row['code']);choices=all_segmentations(code,dictionary);best=min(choices,key=lambda p:(len(p),p)) if choices else None
        assert row['covered']==(best is not None)
        assert (tuple(tuple(p) for p in row['phrases']) if row['phrases'] is not None else None)==best
        code_results[code]=row
        if best is None:continue
        native,segmented=arrays[f'{index:03d}_native'],arrays[f'{index:03d}_segmented'];exact=np.all(native==segmented,-1);checks+=1;covered+=1
        assert int(exact.sum())==row['agreement_count'] and len(exact)==row['inputs']
        assert abs(float((native==segmented).mean())-row['token_agreement'])<1e-12
        if len(best)>1:
            nontrivial+=1;nontrivial_inputs+=len(exact);nontrivial_agreement+=int(exact.sum())
    frequencies=summary['training_frequencies'];weighted=sum(r['count'] for r in frequencies if code_results[tuple(r['code'])]['covered'])
    assert weighted==summary['covered_training_episodes'];assert sum(r['count'] for r in frequencies)==10000
    unsafe_complete=[p for p in meta['programmes'] if tuple(p) not in safe]
    details={'dictionary_size':len(dictionary),'safe_candidates':len(safe),'total_candidates':len(meta['candidates']),
             'covered_complete_codes':covered,'total_complete_codes':len(summary['segmentation']),
             'covered_training_episodes':weighted,'training_episodes':10000,'unsafe_complete_codes':unsafe_complete,
             'uncovered_codes':[r['code'] for r in summary['segmentation'] if not r['covered']],
             'safe_candidates_below99pct_on_heldout':sum(r['calibration_safe'] and r['mean_exact_agreement']<.99 for r in phases['heldout']),
             'nontrivially_segmented_codes':nontrivial,'nontrivial_segmented_agreement':nontrivial_agreement,
             'nontrivial_segmented_inputs':nontrivial_inputs,'official_consumer_checks':summary['official_query_checks']}
    report[name]=details
    for c,h in zip(phases['calibration'],phases['heldout']):
        figure_rows.append({'model':name,'code':json.dumps(c['code']),'calibration_agreement':c['mean_exact_agreement'],
                            'heldout_agreement':h['mean_exact_agreement'],'heldout_worst_continuation':h['worst_continuation_exact_agreement'],
                            'safe':c['safe'],'training_coverage':weighted/10000})
write_json(out/'independent-audit.json',{'source_sha256':checksum(__file__),'checks':checks,'errors':[],
                                       'models':report,'interpretation':'100% segmentation agreement is conditional on covered programmes. Nontrivial inserted-boundary counts are separated from unchanged one-phrase programmes. Uncovered codes are retained.'})
plt=use_headless();fig,axes=plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={'width_ratios':[1,1.9]})
values=[100*report[s]['covered_training_episodes']/10000 for s in ['seed0','seed1']]
axes[0].bar(['Seed 0\nselected at 63k','Seed 1\nfixed at 63k'],values,color=['#397aa6','#da7935']);axes[0].set_ylim(0,110);axes[0].set_ylabel('Training programmes covered (%)')
for i,v in enumerate(values):axes[0].text(i,v+2,f'{v:.2f}%\n{report[f"seed{i}"]["covered_training_episodes"]:,}/10,000',ha='center',fontsize=9)
chosen=[('seed0',[433]),('seed0',[433,84]),('seed1',[31]),('seed1',[31,31]),('seed1',[31,31,201]),('seed1',[31,31,411])]
table=[];colours=[]
for seed,code in chosen:
 r=next(r for r in figure_rows if r['model']==seed and json.loads(r['code'])==code)
 table.append([seed,','.join(map(str,code)),f'{100*r["calibration_agreement"]:.2f}%',f'{100*r["heldout_agreement"]:.2f}%','Safe' if r['safe'] else 'Rejected'])
 colours.append(['#e9f2f6' if r['safe'] else '#fceadf']*5)
axes[1].axis('off');t=axes[1].table(cellText=table,colLabels=['Model','Phrase','Calibration','Held-out','Fixed decision'],cellColours=colours,loc='center',cellLoc='center',colWidths=[.12,.23,.2,.2,.25]);t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.8)
fig.text(.5,-.13,'Fixed rule: mean exact continuation agreement ≥99%. All candidates and rejections retained; no threshold tuning.\nCoverage is fidelity of the learned code, not task correctness. [31,31] remains rejected.',ha='center',fontsize=9)
save_figure(fig,out/'boundary-discovery',title='Unlabelled boundary discovery recovers useful units but does not close the full library',data=figure_rows);fig.savefig(out/'boundary-discovery.png',dpi=200,bbox_inches='tight');plt.close(fig)
print(json.dumps(report))
