"""Prepare the evidence and vector figures for the seven-minute talk."""
from collections import Counter
from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pymupdf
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
def reference_crops():
    with pymupdf.open(HERE.parent/'NLI/presentation.pdf') as original:
        for page, rect, name in [(10,(65,275,882,412),'interface'),(13,(65,295,882,385),'recurrence'),(36,(318,313,631,352),'library')]:
            box=pymupdf.Rect(*rect)
            with pymupdf.open() as crop:
                dest=crop.new_page(width=box.width,height=box.height)
                dest.show_pdf_page(dest.rect,original,page,clip=box)
                crop.save(OUT/f'{name}.pdf',garbage=4,deflate=True)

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
    reference_crops()
    coherence()
    partial_tag()
    meta_result()
    evidence()
