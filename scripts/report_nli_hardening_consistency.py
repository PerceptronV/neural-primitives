"""Summarise the fixed-bank hardening retrospective without re-running models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from language_regularisation.analysis.figures import save_figure, use_headless


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = json.loads((root/'plan.json').read_text())
    assert json.loads((root/'execution-status.json').read_text())['status']=='complete'
    results, arrays, rows, matrices = {}, {}, [], {}
    for run in plan['runs']:
        rid = run['id']
        bank = np.load(root/f'bank-{run["group"]}.npz')
        audit = json.loads((root/rid/'evaluation.json').read_text())
        assert digest(root/rid/'outputs.npz') == audit['outputs_sha256']
        assert digest(root/f'bank-{run["group"]}.npz') == audit['bank_sha256']
        data = np.load(root/rid/'outputs.npz')
        enc = json.loads((root/rid/'encodings.json').read_text())
        steps, pred = data['steps'], data['predictions']
        lookup = {int(s):i for i,s in enumerate(steps)}
        masks = (pred[1:]==pred[:-1]).all(-1)
        non_skip = (bank['codes']!=0).any(-1)
        own = data['native_bank_indices'][lookup[60000]] if 60000 in lookup else None
        matrix = np.stack([(pred==p).all(-1).mean(-1) for p in pred])*100
        assert np.array_equal(matrix,matrix.T) and np.all(np.diag(matrix)==100)
        matrices[rid] = matrix
        late = np.isin(steps[1:],[80000,90000,100000])
        middle = np.isin(steps[1:],[50000,60000])
        def metric(mask, columns=None, masks=masks):
            if not mask.any():
                return None
            values = masks[mask]
            if columns is not None:
                values = values[:,columns]
            return float(values.mean()*100) if values.size else None
        result = {'label':run['label'],'group':run['group'], 'last_step':int(steps[-1]),
                  'bank_pairs':len(non_skip),'all_skip_pairs':int((~non_skip).sum()),
                  'late_intervals':int(late.sum()), 'middle_consistency':metric(middle),
                  'late_consistency':metric(late), 'late_non_skip':metric(late,non_skip),
                  'own60_late':metric(late,own) if own is not None else None,
                  'own60_middle':metric(middle,own) if own is not None else None,
                  'native_final_task_accuracy_fixed_D1':float(data['native_correct'][-1].mean()*100)}
        result['late_minus_middle'] = (result['late_consistency']-result['middle_consistency']
                if result['late_consistency'] is not None and result['middle_consistency'] is not None else None)
        if 60000 in lookup and 100000 in lookup:
            retention=(pred[lookup[60000]]==pred[lookup[100000]]).all(-1)
            result['retention60_100']=float(retention.mean()*100)
            result['own60_retention60_100']=float(retention[own].mean()*100)
        records=enc['records']
        for i,step in enumerate(steps):
            rec=records[i]
            row={'run':rid,'label':run['label'],'group':run['group'],'step':int(step),
                 'previous_step':int(steps[i-1]) if i else None,
                 'consistency':float(masks[i-1].mean()*100) if i else None,
                 'non_skip_consistency':float(masks[i-1,non_skip].mean()*100) if i and non_skip.any() else None,
                 'own60_consistency':float(masks[i-1,own].mean()*100) if i and own is not None else None,
                 'task_accuracy':float(data['native_correct'][i].mean()*100),
                 'generator_temperature':rec['temperatures']['producer'],
                 'interpreter_temperature':rec['temperatures']['interpreter'],
                 'entropy_bits':rec['mean_entropy_bits'],
                 'max_probability':rec['mean_max_probability'],
                 'all_skip_programmes':rec['all_skip_programmes']}
            rows.append(row)
        results[rid]=result
        arrays[rid]={'late_values':masks[late].mean(0) if late.any() else None,
                     'episodes':bank['episode_index'], 'non_skip':non_skip}
    # Paired episode-cluster bootstrap; this is probe uncertainty, not seed uncertainty.
    rng=np.random.default_rng(20261202)
    weights=rng.multinomial(512,np.full(512,1/512),size=3000)
    contrasts=[]
    for a,b,meaning in [('fresh512_coldG','fresh512_warm','generator hardening; fresh'),
                        ('cont_GD','cont_D','generator hardening; continuation'),
                        ('cont_GD','cont_G','interpreter hardening; continuation'),
                        ('fresh16_cold','fresh16_warm','both temperatures; confounded')]:
        aa,bb=arrays[a],arrays[b]
        assert np.array_equal(aa['episodes'],bb['episodes'])
        delta=aa['late_values']-bb['late_values']
        ep=aa['episodes']
        counts=np.bincount(ep,minlength=512)
        sums=np.bincount(ep,weights=delta,minlength=512)
        boot=(weights@sums)/(weights@counts)*100
        contrasts.append({'a':a,'b':b,'interpretation':meaning,
                          'late_difference_pp':float(delta.mean()*100),
                          'paired_probe_95_interval':np.quantile(boot,[.025,.975]).tolist(),
                          'own60_late_difference_pp':results[a]['own60_late']-results[b]['own60_late'],
                          'late_minus_middle_difference_pp':results[a]['late_minus_middle']-results[b]['late_minus_middle']})
    # A second shared bank: only the paired generators' 60k codes, excluding early codes.
    for contrast in contrasts:
        a,b=contrast['a'],contrast['b']
        da=np.load(root/a/'outputs.npz')
        db=np.load(root/b/'outputs.npz')
        ia=int(np.flatnonzero(da['steps']==60000)[0])
        ib=int(np.flatnonzero(db['steps']==60000)[0])
        indices=np.unique(np.concatenate([da['native_bank_indices'][ia],db['native_bank_indices'][ib]]))
        sensitivity={}
        for rid,data in [(a,da),(b,db)]:
            pred=data['predictions'][:,indices]
            matches=(pred[1:]==pred[:-1]).all(-1)
            late=matches[np.isin(data['steps'][1:],[80000,90000,100000])].mean()*100
            middle=matches[np.isin(data['steps'][1:],[50000,60000])].mean()*100
            sensitivity[rid]={'middle':float(middle),'late':float(late),'change':float(late-middle)}
        contrast['shared60_bank_pairs']=len(indices)
        contrast['shared60_sensitivity']=sensitivity
        contrast['shared60_late_difference_pp']=sensitivity[a]['late']-sensitivity[b]['late']
        contrast['shared60_change_difference_pp']=sensitivity[a]['change']-sensitivity[b]['change']
    # Check the original cold run against the earlier full G-by-D grid.
    old=np.load(root.parent/'nli-checkpoint-grid-20261202-v1/predictions.npz')
    data=np.load(root/'fresh512_coldG'/'outputs.npz')
    for gi in range(10):
        indices=data['native_bank_indices'][gi]
        for di in range(10):
            assert np.array_equal(data['predictions'][di,indices],old['predictions'][gi,di])
    np.savez_compressed(root/'consistency-matrices.npz',**matrices)
    summary={'metric':'same input and hard program; exact complete-output agreement; soft states; D temperature1',
             'late_intervals':'70–80,80–90,90–100k; partial counts explicitly marked',
             'middle_intervals':'40–50,50–60k','runs':results,'matched_contrasts':contrasts,
             'bootstrap':'3000 paired episode-cluster resamples; seed20261202; not training-seed uncertainty',
             'old_grid_exact_prediction_checks':100,
             'limitations':['one training seed; continuations share parent',
                            'shared group banks include codes not generated by each individual run',
                            'own60 sensitivity uses different banks across models',
                            'fixed D1 isolates parameter change but differs from native-temperature validation',
                            'consistency may preserve wrong outputs; no target labels enter consistency',
                            'no fixed0.5/0.5 additional100k continuation exists']}
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt=use_headless()
    panels=[('fresh512','Fresh 4×512 (reuse run captured through 80k)'),
            ('continuations','4×512 continuations (additional updates)'),
            ('fresh16','Fresh 4×16 (both schedules differ)'),
            ('controls','Failed / stopped controls (available prefixes)')]
    fig,axes=plt.subplots(3,4,figsize=(19,11),sharex='col')
    for col,(group,title) in enumerate(panels):
        members=[r for r in plan['runs'] if (r['group']==group if group!='controls'
                 else r['group'] in ['hard_STE','stopped8','stopped32','stopped64'])]
        for run in members:
            rr=[r for r in rows if r['run']==run['id']]
            x=np.array([r['step'] for r in rr])/1000
            line=axes[0,col].plot(x[1:],[r['consistency'] for r in rr[1:]],'.-',label=run['label'])[0]
            colour=line.get_color()
            axes[1,col].plot(x,[r['task_accuracy'] for r in rr],'.-',color=colour)
            axes[2,col].plot(x,[r['generator_temperature'] for r in rr],color=colour)
            axes[2,col].plot(x,[r['interpreter_temperature'] for r in rr],color=colour,linestyle='--',alpha=.65)
        axes[0,col].set_title(title,fontsize=10)
        axes[0,col].legend(fontsize=7,loc='lower left')
        for row in [0,1]:
            axes[row,col].set_ylim(-2,102)
            axes[row,col].axvspan(70,100,color='grey',alpha=.08)
        axes[2,col].set_yscale('log')
        axes[2,col].set_ylim(.085,10)
        axes[2,col].set_xlabel('Updates (thousands)')
        axes[2,col].set_xlim(0,100)
    axes[0,0].set_ylabel('Adjacent 10k output agreement (%)')
    axes[1,0].set_ylabel('Task accuracy at native codes (%)')
    axes[2,0].set_ylabel('Training temperature\nsolid G; dashed D')
    fig.text(.5,.015,'Fixed code/input bank within each group; hard programs, soft states, evaluation D temperature 1. '
             'Consistency can preserve wrong outputs.\n512 training probe specifications; no validation labels used. '
             'Grey: late 70–100k. All runs seed 0; stopped runs retain their available prefixes.',ha='center',fontsize=10)
    fig.subplots_adjust(left=.05,right=.99,top=.91,bottom=.1,hspace=.17,wspace=.2)
    save_figure(fig,root/'hardening-consistency',title='Does aggressive program hardening accompany interpreter meaning drift?',data=rows)
    fig.savefig(root/'hardening-consistency.png',dpi=130,bbox_inches='tight')
    plt.close(fig)
    # Compact sensitivity plot: same code bank fixed at each run's G60k.
    fig,ax=plt.subplots(1,3,figsize=(15,4.7))
    for a,(group,title) in zip(ax,panels[:3]):
        for run in [r for r in plan['runs'] if r['group']==group]:
            rr=[r for r in rows if r['run']==run['id'] and r['step']>=60000 and r['own60_consistency'] is not None]
            a.plot([r['step']/1000 for r in rr],[r['own60_consistency'] for r in rr],'.-',label=run['label'])
        a.set_title(title,fontsize=9)
        a.set_ylim(0,102)
        a.set_xlabel('Updates (thousands)')
        a.legend(fontsize=7)
    ax[0].set_ylabel('Adjacent 10k output agreement (%)')
    fig.text(.5,.015,'Sensitivity: each run fixes its own 512 G60k programs. Banks differ across runs; '
             'D temperature remains 1. First point compares 50–60k.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.82,bottom=.18)
    save_figure(fig,root/'own60-consistency',title='Sensitivity to the fixed program bank',data=rows)
    plt.close(fig)
    (root/'report-source.py').write_bytes(Path(__file__).read_bytes())
    checks={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file() and p.name!='artifact-checksums.json'}
    (root/'artifact-checksums.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
