"""Prepare the evidence and vector figures for the seven-minute talk."""
from collections import Counter
from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from language_regularisation.analysis.figures import save_figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT/'runs'
OUT = HERE/'assets/talk'
OUT.mkdir(exist_ok=True)
for font in (HERE/'assets/fonts').glob('*.ttf'):
    font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':'EB Garamond','font.size':17,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42})
blue, green, gold = '#25678a','#28775e','#b86c22'
def read(path):
    return json.loads(path.read_text())
def csvrows(path):
    with path.open() as source:
        return list(csv.DictReader(source))
def save(fig, name, title, rows):
    fig.tight_layout()
    save_figure(fig,OUT/name,title=title,data=rows)
    csv_path = OUT/f'{name}.csv'
    csv_path.write_text(csv_path.read_text())
    plt.close(fig)
def annealing_accuracy():
    run = RUN/'nli-4x512-gen01-int05-20261117-v1'
    accuracy = csvrows(run/'figures-four-accuracy-20261117-v1/four-validation-accuracies.csv')
    with (run/'training/progress.jsonl').open() as stream:
        temperatures = {r['update']: r['temperatures'] for r in map(json.loads, stream)
                        if 'temperatures' in r}
    steps = sorted({1, *(int(row['update']) for row in accuracy)})
    modes = [
        ('soft_program_soft_state', 'Relaxed program / relaxed state', '#0072B2', '-', None),
        ('hard_program_soft_state', 'Hard program / relaxed state', '#D55E00', '--', 'o'),
        ('soft_program_hard_state', 'Relaxed program / hard state', '#00866D', '-', 's'),
        ('hard_program_hard_state', 'Hard program / hard state', '#8B418C', '--', '+'),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 5.0))
    temp = ax.twinx()
    rows = []
    for mode, label, colour, style, marker in modes:
        samples = sorted((int(r['update']), float(r['exact_accuracy_percent']))
                         for r in accuracy if r['condition'] == mode)
        ax.plot([s/1000 for s, _ in samples], [a for _, a in samples], style,
                color=colour, marker=marker, ms=7, mfc='none', mew=1.4, lw=2.4,
                label=label)
        rows.extend(dict(update=s, series=mode, unit='percent', value=a) for s,a in samples)
    for field, label, style, colour in [
        ('producer', 'Generator temperature', ':', '#50535B'),
        ('interpreter', 'Interpreter temperature', '-.', '#91723D'),
    ]:
        values = [temperatures[s][field] for s in steps]
        temp.plot([s/1000 for s in steps], values, style, color=colour, lw=1.9, label=label)
        rows.extend(dict(update=s, series=field, unit='temperature', value=v) for s,v in zip(steps,values))
    ax.set(xlim=(0,101), ylim=(-3,102), xlabel='Training updates (thousands)',
           ylabel='Exact validation accuracy (%)', xticks=[0,20,40,63,80,100], yticks=[0,20,40,60,80,100])
    ax.axvline(63, lw=0.8, color='0.75', zorder=0)
    ax.grid(axis='y', color='0.9', lw=0.7)
    temp.set_yscale('log')
    ticks = [0.1, 0.5, 1, 2, 4, 8]
    temp.set(ylim=(0.09,9), ylabel='Temperature (log scale)')
    temp.set_yticks(ticks, labels=[str(t) for t in ticks])
    temp.tick_params(which='minor', right=False, labelright=False)
    temp.spines['right'].set_visible(True)
    handles = ax.lines[:4] + temp.lines[:2]
    ax.legend(handles, [h.get_label() for h in handles], loc='lower center',
              bbox_to_anchor=(0.5,1.01), ncol=3, frameon=False, fontsize=15,
              columnspacing=1.4, handlelength=2.7)
    save(fig,'annealing-accuracy','Validation accuracy and annealing in the from-scratch 4 × 512 run',rows)


def coherence():
    probes=RUN/'nli-historical-dynamics-20261202-v1/probes'
    data=RUN/'nli-paper-control-20261103-v1/dataset'
    source=np.load(probes/'evidence.npz')
    indices=source['training_indices']
    for side in ('x','y'):
        raw=np.load(data/f'train_fit.{side}.npy',mmap_mode='r')
        assert np.array_equal(raw[indices].astype(int)+1,source[side])
    labels=np.load(data/'train_fit.evaluator.npy',mmap_mode='r')[indices]
    first,second=np.triu_indices(len(labels),1)
    same=labels[first]==labels[second]
    rows=[]
    for path in sorted(probes.glob('probe-*.npz')):
        step=int(path.stem.split('-')[1])
        z=np.load(path)['codes']
        match=(z[first]==z[second]).all(1)
        for name,mask in [('Same operation',same),('Different operations',~same)]:
            rows.append(dict(step=step,series=name,matched=int(match[mask].sum()),total=int(mask.sum()),percent=100*match[mask].mean()))
    fig,ax=plt.subplots(figsize=(7.9,3.0))
    for name,col in [('Same operation',blue),('Different operations',gold)]:
        selected=[r for r in rows if r['series']==name]
        ax.plot([r['step']/1000 for r in selected],[r['percent'] for r in selected],'o-',color=col,label=name,ms=4)
    ax.set(xlabel='Training updates (thousands)',ylabel='Same code (%)',ylim=(-3,105))
    ax.legend(frameon=False,loc='center right')
    save(fig,'episode-agreement','Exact four-slot agreement across distinct episodes on a fixed 512-specification training probe',rows)

def partial_tag():
    path=RUN/'seven-minute-partial-tag-20261203-v1'
    rows=read(path/'metrics.json')
    fig,ax=plt.subplots(figsize=(7.8,3.0))
    for tag,col,label,style in [(False,blue,'Untagged output position','o-'),(True,gold,'Tagged output position','x--')]:
        rr=[r for r in rows if r['at_tagged_position']==tag]
        ax.plot([r['tagged_count'] for r in rr],[100*r['rotate']/r['n'] for r in rr],style,color=col,label=label)
    ax.set(xlabel='Positions given the value-3 tail (out of 20)',ylabel='Rotate-left-2 matches (%)',ylim=(-4,104),xticks=[0,5,10,15,20])
    ax.legend(frameon=False,fontsize=14,loc='lower right')
    save(fig,'partial-tag','Token 56 on 1,024 lists. Positions where increment and rotation agree are excluded from this comparison.',rows)

def meta_result():
    audit=read(HERE/'meta-evidence-audit.json')
    rows=[]
    for parent,name,outer in [(0,'meta-structure-anchor-20261203-v2/acquisition',[0,1]),(1,'meta-structure-anchor-parent-seed1-20261203-v1/acquisition',[0])]:
        for step in [32,16384]:
            sub=[r for r in audit['records'] if r['campaign']==name and r['updates']==step and r['split']=='bidirectional']
            for seed in [3100,3101,3102]:
                by={r['condition']:r['accuracy'] for r in sub if r['consumer_seed']==seed}
                delta=100*(np.mean([by[f'meta_{s}'] for s in outer])-by['original'])
                rows.append(dict(parent=parent,consumer_seed=seed,updates=step,delta_pp=delta))
    fig,ax=plt.subplots(figsize=(7.8,2.9))
    for i in [0,1]:
        for j,step in enumerate([32,16384]):
            rr=[r['delta_pp'] for r in rows if r['parent']==i and r['updates']==step]
            x=j+[-.10,.10][i]
            ax.scatter(x+np.linspace(-.03,.03,3),rr,s=26,color=[blue,gold][i],label=f'Parent {i+1}' if j==0 else None)
            ax.plot([x-.055,x+.055],[np.mean(rr)]*2,color=[blue,gold][i],lw=3)
    ax.axhline(0,color='#888888',lw=.8)
    ax.set(xlim=(-.45,1.5),xticks=[0,1],xticklabels=['32 learner updates','16,384 learner updates'],ylabel='Accuracy change (pp)')
    ax.legend(frameon=False,fontsize=13)
    save(fig,'acquisition','Paired fresh-interpreter bidirectional accuracy change after meta-training, by parent',rows)

def shape_acquisition_curves():
    records = read(HERE/'meta-evidence-audit.json')['records']
    campaigns = ['meta-structure-anchor-20261203-v2/acquisition',
                 'meta-structure-anchor-parent-seed1-20261203-v1/acquisition']
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.4, 4.3))
    rows = []
    for parent, (campaign, ax) in enumerate(zip(campaigns, axes)):
        data = [r for r in records if r['campaign']==campaign and r['split']=='bidirectional']
        steps = sorted({r['updates'] for r in data})
        for label,conditions,colour,marker in [
            ('Original generator', ['original'], blue, 'o'),
            ('Meta-trained generator', ['meta_0','meta_1'] if parent==0 else ['meta_0'], gold, 's'),
        ]:
            curves = []
            for seed in (3100,3101,3102):
                points = []
                for step in steps:
                    matches = [r for r in data if r['consumer_seed']==seed and
                               r['updates']==step and r['condition'] in conditions]
                    assert sorted(r['condition'] for r in matches)==sorted(conditions)
                    accuracy = 100*np.mean([r['correct']/r['records'] for r in matches])
                    rows.append(dict(parent=parent,learner_seed=seed,updates=step,
                                     generator=label,accuracy_percent=accuracy))
                    points.append(accuracy)
                curves.append(points)
            ys = np.asarray(curves)
            ax.fill_between(steps,ys.min(0),ys.max(0),color=colour,alpha=.15)
            ax.plot(steps,ys.mean(0),color=colour,marker=marker,ms=4,label=label)
        ax.set_xscale('symlog',linthresh=1)
        ax.set(xticks=[0,8,32,512,16384],xticklabels=['0','8','32','512','16,384'],
               ylim=(0,101),xlabel='Fresh interpreter updates',title=f'Parent {parent}')
        ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Shape selection accuracy (%)')
    axes[1].legend(loc='lower right',frameon=False,fontsize=15)
    save(fig,'shape-acquisition-curves','Shape selection across learner ages (bidirectional evaluation)',rows)

def evidence():
    factorial=read(RUN/'nli-hardening-factorial-20261116-v1/figures-20261117-v2/final-validation.json')
    column=['soft_program_soft_state','hard_program_soft_state','soft_program_hard_state','hard_program_hard_state']
    matrix={}
    for name,v in factorial.items():
        matrix[name]=[]
        for cond in column:
            r=v['conditions'][cond]
            assert r['queries']==15000 and r['correct']/15000==r['exact_accuracy']
            matrix[name].append(r['correct'])
    meta=[]
    for stream in range(2):
        rr=read(RUN/f'seven-minute-nli-meta-20261203-v1/seed{stream}/results.json')
        original={r['id']:r for r in rr if r['age']==0}
        for age in [0,8,16,32]:
            checkpoint=[r for r in rr if r['age']==age]
            assert len(checkpoint)==23 and all(r['records']==32 for r in checkpoint)
            for r in checkpoint:
                modal,count=Counter(tuple(z) for z in r['codes']).most_common(1)[0]
                assert list(modal)==r['modal_code'] and count==r['count']
            meta.append(dict(stream=stream,age=age,kept=sum(x==y for r in checkpoint for x,y in zip(r['codes'],original[r['id']]['codes'])),correct=sum(r['correct'] for r in checkpoint),modal_tasks=sum(r['modal_code']==original[r['id']]['modal_code'] for r in checkpoint)))
    (OUT/'numbers.json').write_text(json.dumps(dict(hardening_correct=matrix,meta=meta,probe80=read(RUN/'seven-minute-token80-20261203-v1/metrics.json')),indent=2)+'\n')

def phrasebook():
    """Publish all 16 frozen entries, including their failures on binary inputs."""
    path = RUN/'primitive-semantics-phrasebook-20261203-v1/annotated-phrasebook.json'
    with (OUT/'phrasebook.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['compact_id','original_symbol','interpretation_on_uniform_inputs',
                         'uniform_exact','uniform_lists','binary_exact','binary_lists'])
        for row in read(path):
            uniform, binary = (row['scores'][part] for part in ('iid','binary'))
            writer.writerow([row['dictionary_id'], row['expansion'][0], row['empirical_interpretation'],
                             round(uniform['list_accuracy']*uniform['lists']), uniform['lists'],
                             round(binary['list_accuracy']*binary['lists']), binary['lists']])

if __name__=='__main__':
    phrasebook()
    annealing_accuracy()
    coherence()
    partial_tag()
    meta_result()
    shape_acquisition_curves()
    evidence()
