"""Plot matched noise conditions across frozen checkpoints with seed variation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.nli_paper_control.model import temperatures
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);args=parser.parse_args()
    root=args.input;status=json.loads((root/'status.json').read_text());assert status['status']=='complete'
    records=json.loads((root/'factorial-noise.json').read_text())
    config=json.loads((root.parent/'request.json').read_text())
    training=Path(config['training']);annealing=json.loads((training/'config.json').read_text())['annealing']
    steps=sorted({r['step'] for r in records});rows=[]
    plt=use_headless();fig,axes=plt.subplots(3,1,figsize=(10,10),sharex=True)
    for pn,cn,label,colour in [(False,False,'No noise','#243b53'),(True,False,'Producer only','#2b83ba'),(False,True,'Interpreter only','#e68a24'),(True,True,'Both networks','#b64062')]:
        means={key:[] for key in ['exact_accuracy','nll']};stds={key:[] for key in means}
        for step in steps:
            group=[r for r in records if r['step']==step and r['producer_noise']==pn and r['consumer_noise']==cn]
            assert len(group)==3
            for key, sequence in means.items():
                values=np.array([r[key] for r in group])*(100 if key=='exact_accuracy' else 1)
                sequence.append(float(values.mean()));stds[key].append(float(values.std(ddof=1)))
            temp=temperatures(annealing,step)
            rows.append({'checkpoint':step,'condition':label,'producer_noise':pn,'interpreter_noise':cn,
                'accuracy_percent':means['exact_accuracy'][-1],'accuracy_noise_seed_sd':stds['exact_accuracy'][-1],
                'nll':means['nll'][-1],'nll_noise_seed_sd':stds['nll'][-1],
                'correct_across_three_replicates':sum(round(r['exact_accuracy']*status['queries']) for r in group),
                'queries_per_replicate':status['queries'],'replicates':3,
                'token_accuracy_percent':100*np.mean([r['token_accuracy'] for r in group]),
                'producer_temperature':temp['producer'],'interpreter_temperature':temp['interpreter']})
        for ax,key in zip(axes[:2],['exact_accuracy','nll']):
            ax.errorbar(np.array(steps)/1000,means[key],yerr=stds[key],label=label,color=colour,marker='o',ms=4,lw=1.5,capsize=3)
    axes[0].set(ylabel='Whole-list validation accuracy (%)',ylim=(-1,45),title='Exact accuracy: noise usually hurts, but its effect changes with training')
    axes[1].set(ylabel='NLL / output token (nats)',title='Loss with producer and interpreter noise',ylim=(0,None))
    for ax in axes[:2]:
        ax.axvline(23,color='#8a97a5',ls=':',lw=1);ax.legend(fontsize=9,ncol=2)
    xs=np.array([0,1,*steps])
    figure_rows=list(rows)
    for step in [0,1]:
        schedule_row={key:"" for key in rows[0]}
        schedule_row.update(checkpoint=step,condition="annealing_schedule",producer_temperature=temperatures(annealing,step)["producer"],interpreter_temperature=temperatures(annealing,step)["interpreter"])
        figure_rows.append(schedule_row)
    for part,colour,style in [('producer','#17836a','-'),('interpreter','#8053a2','--')]:
        axes[2].plot(xs/1000,[temperatures(annealing,int(x))[part] for x in xs],label=part.capitalize(),color=colour,ls=style)
    axes[2].set(yscale='log',ylabel='Temperature (log scale)',xlabel='Optimiser updates (thousands)',title='Each checkpoint uses its original annealed temperatures',xlim=(0,100))
    axes[2].set_yticks([.1,.5,1,2,8],['0.1','0.5','1','2','8']);axes[2].legend()
    fig.text(.5,.015,'Same 460 validation episodes / 1,380 queries at every checkpoint; 20 episodes per primitive.\nError bars: SD across three Gumbel-noise seeds, not independent training runs. Vertical line: 23k peak checkpoint.\nNo updates, query-guided search, sample selection or voting. All evaluations use the same support/query layout.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.95));save_figure(fig,root/'checkpoint-noise-comparison',title='4×16 endpoint 0.1: validation with and without Gumbel noise',data=figure_rows)
    fig.savefig(root/'checkpoint-noise-comparison.png',dpi=130,bbox_inches='tight');plt.close(fig)
    write_json(root/'summary.json',rows)


if __name__=='__main__':
    main()
