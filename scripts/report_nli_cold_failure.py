"""PDF summaries of the retained cold-NLI diagnostic measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from language_regularisation.analysis.figures import save_figure, use_headless


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--name',default='figures');args=parser.parse_args()
    root=args.input;out=root/args.name;out.mkdir(exist_ok=False)
    read=lambda name:json.loads((root/name).read_text())
    progress=[r for r in read('recorded-progress.json') if 70000<=r['update']<=100000]
    validation=[r for r in read('recorded-validation.json') if r['update']>=70000]
    weights=[r for r in read('weights.json') if r['update']>=70000]
    native=read('native.json');steps=[70000,80000,90000,100000]
    plt=use_headless();fig,axes=plt.subplots(3,2,figsize=(12,10),sharex=True)
    rows=[]
    def curve(ax,series,x,y,label,**kwargs):
        ax.plot(np.array(x)/1000,y,label=label,**kwargs)
        rows.extend({'series':series,'update':u,'value':float(v)} for u,v in zip(x,y))
    curve(axes[0,0],'train_nll_per_token',[r['update'] for r in progress],[r['nll']/20 for r in progress],'Train (Gumbel)',lw=.8)
    curve(axes[0,0],'val_nll_per_token',[r['update'] for r in validation],[r['loss'] for r in validation],'Validation',lw=1.5)
    axes[0,0].set(title='Loss continues to rise',ylabel='NLL / token (nats)')
    for key,label in [('gradient_norm','Whole pair'),('producer_gradient_norm','Producer')]:
        curve(axes[0,1],key,[r['update'] for r in progress],[r[key] for r in progress],label,lw=.8)
    axes[0,1].axhline(2,color='black',ls='--',label='Clipping threshold: 2');axes[0,1].set(yscale='log',ylabel='Raw gradient norm',title='Logged gradients, before clipping')
    for part in ['producer','consumer']:
        base=weights[0][part]['norm']
        curve(axes[1,0],part+'_norm_change_percent',steps,[(r[part]['norm']/base-1)*100 for r in weights],part.capitalize(),marker='o')
        curve(axes[1,1],part+'_adam_update_norm',steps,[r['reconstructed_last_adam_update_norm'][part] for r in weights],part.capitalize(),marker='o')
    axes[1,0].set(title='Weight norms grow modestly',ylabel='Norm change relative to 70k (%)')
    axes[1,1].set(title='Last Adam step reconstructed from saved moments',ylabel='Parameter-update L2 norm')
    for key,label in [('program_confidence','Program confidence'),('wrong_confidence','Confidence on wrong output values'),('target_floor_fraction','Correct-value probability ≤ 1e−9')]:
        curve(axes[2,0],key,steps,[100*native[str(s)][key] for s in steps],label,marker='o')
    axes[2,0].set(ylabel='Percent',title='Increasingly confident wrong predictions',ylim=(0,105))
    for key,label in [('program_entropy_bits','Program entropy / slot'),('output_entropy','Output entropy / position')]:
        curve(axes[2,1],key,steps,[native[str(s)][key] for s in steps],label,marker='o')
    axes[2,1].set(ylabel='Entropy (bits)',title='Both distributions sharpen',yscale='log')
    for ax in axes.flat:
        ax.legend(fontsize=8);ax.set_xlim(70,100);ax.set_xlabel('Optimiser updates (thousands)')
    fig.text(.5,.015,'4×16, endpoint 0.1, seed 0. Native evaluation uses all 5,000 validation episodes / 15,000 queries.\nGradients are sampled every 100 updates; weight and Adam statistics are available at saved 10k checkpoints.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.95));save_figure(fig,out/'training-diagnostics',title='Cold 4×16 failure: gradients, weights and confidence',data=rows)
    fig.savefig(out/'training-diagnostics.png',dpi=140,bbox_inches='tight');plt.close(fig)
    swaps=[r for r in read('swaps.json') if r['producer_update']>=70000 and r['consumer_update']>=70000]
    symbols=read('followup-v2/single-symbols.json')
    grid=[r for r in read('followup-v2/temperature-grid.json') if r['step']==100000]
    fig,axes=plt.subplots(2,2,figsize=(12,9));rows=[]
    matrix=np.array([[next(r['accuracy'] for r in swaps if r['producer_update']==p and r['consumer_update']==c)*100 for c in steps] for p in steps])
    ax=axes[0,0];im=ax.imshow(matrix,vmin=0,vmax=12,cmap='viridis');fig.colorbar(im,ax=ax,label='Exact validation accuracy (%)')
    for i in range(4):
        for j in range(4):
            ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]<6 else 'black')
            rows.append({'experiment':'swap','producer':steps[i],'consumer':steps[j],'x':'accuracy','value':matrix[i,j]})
    ax.set(xticks=range(4),xticklabels=['70k','80k','90k','100k'],yticks=range(4),yticklabels=['70k','80k','90k','100k'],xlabel='Interpreter checkpoint',ylabel='Producer checkpoint',title='Swap networks at fixed temperatures 0.5 / 0.5');ax.grid(False)
    pts=sorted({r['producer_temperature'] for r in grid});cts=sorted({r['interpreter_temperature'] for r in grid})
    matrix=np.array([[next(r['nll'] for r in grid if r['producer_temperature']==p and r['interpreter_temperature']==c) for c in cts] for p in pts])
    ax=axes[0,1];im=ax.imshow(matrix,aspect='auto',cmap='magma_r');fig.colorbar(im,ax=ax,label='NLL / token')
    for i in range(len(pts)):
        for j in range(len(cts)):
            ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]>9 else 'black')
            rows.append({'experiment':'temperature','producer':pts[i],'consumer':cts[j],'x':'nll','value':matrix[i,j]})
    ax.set(xticks=range(len(cts)),xticklabels=[f'{x:.3g}' for x in cts],yticks=range(len(pts)),yticklabels=[f'{x:.3g}' for x in pts],xlabel='Interpreter temperature',ylabel='Producer temperature',title='100k: all 20 settings still have 0% exact accuracy');ax.grid(False)
    ax=axes[1,0]
    for condition,style in [('native','--'),('fixed_0.5','-')]:
        for metric,colour in [('exact','#2563a6'),('token','#d65b23')]:
            values=[next(r['scores']['R2'][metric] for r in symbols if r['step']==s and r['token']==11 and r['condition']==condition)*100 for s in steps]
            ax.plot(np.array(steps)/1000,values,ls=style,color=colour,marker='o',label=f'{metric}, {condition}')
            rows.extend({'experiment':'symbol11_R2_'+condition,'producer':'one_hot','consumer':s,'x':metric,'value':v} for s,v in zip(steps,values))
    ax.set(title='Same symbol 11 loses its rotate-by-2 behaviour',ylabel='Agreement with rotate-by-2 (%)',xlabel='Interpreter checkpoint (thousands)',ylim=(-3,105));ax.legend(fontsize=8)
    ax=axes[1,1]
    for target in ['I2','I3']:
        values=[next(r['scores'][target]['token'] for r in symbols if r['step']==s and r['token']==4 and r['condition']=='fixed_0.5')*100 for s in steps]
        ax.plot(np.array(steps)/1000,values,marker='o',label=target+' (increment '+target[1:]+')')
        rows.extend({'experiment':'symbol4_fixed_0.5','producer':'one_hot','consumer':s,'x':target+'_token','value':v} for s,v in zip(steps,values))
    ax.set(title='Same symbol 4 changes its increment behaviour',ylabel='Correct output values (%)',xlabel='Interpreter checkpoint (thousands)',ylim=(-3,105));ax.legend(fontsize=8)
    fig.text(.5,.015,'Swaps/temperature controls: fixed 460-episode, 1,380-query subset (20 episodes per primitive); seed 20261116.\nSymbol probes: identical 256 inputs and [symbol, 0, 0, 0] one-hot programs; decoder-only intervention. No weights updated.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.95));save_figure(fig,out/'mechanism-probes',title='Cold 4×16 failure: code mismatch versus interpreter degradation',data=rows)
    fig.savefig(out/'mechanism-probes.png',dpi=140,bbox_inches='tight');plt.close(fig)


    sampling=read('noise-v2/sampling-mismatch.json');noise=read('noise-v2/factorial-noise.json')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7));rows=[]
    for key,label in [('validation_mean_max_probability','Noise-free program confidence'),('expected_training_slot_argmax_disagreement','Training: any given slot differs'),('expected_training_program_argmax_disagreement','Training: at least one slot differs')]:
        values=[r[key]*100 for r in sampling];axes[0].plot(np.array(steps)/1000,values,marker='o',label=label)
        rows.extend({'experiment':'mismatch','condition':key,'update':step,'value':value} for step,value in zip(steps,values))
    axes[0].axhline(57.8331,color='black',ls=':',label='Minimum program disagreement from normalisation')
    axes[0].set(xlabel='Checkpoint (thousands)',ylabel='Percent',ylim=(0,105),title='Annealing sharpens samples; it does not remove Gumbel noise');axes[0].legend(fontsize=8)
    labels=[];means=[];stds=[]
    for pn,cn,label in [(False,False,'No noise'),(True,False,'Producer'),(False,True,'Interpreter'),(True,True,'Both')]:
        records=[r for r in noise if r['producer_noise']==pn and r['consumer_noise']==cn]
        values=[r['nll'] for r in records];means.append(np.mean(values));stds.append(np.std(values,ddof=1));labels.append(label)
        rows.extend({'experiment':'noise_NLL','condition':label+'_seed'+str(r['seed']),'update':100000,'value':r['nll']} for r in records)
    axes[1].bar(labels,means,yerr=stds,capsize=4,color=['#687a8a','#2784ad','#9770b4','#d77c45'])
    axes[1].set(ylabel='NLL / token',title='100k: adding noise does not recover task performance')
    for i,mean in enumerate(means):axes[1].text(i,mean+.25,f'{mean:.2f}',ha='center',fontsize=9)
    axes[1].set_ylim(0,16)
    fig.text(.5,.015,'Fixed 460-episode / 1,380-query validation subset. Noise bars: mean ± SD over three noise seeds, not training seeds.\nNormalisation bound concerns symbol identity, not semantic failure: different programs could still have the same meaning.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.94));save_figure(fig,out/'noise-mismatch',title='Normalised 16-symbol Gumbel channel: persistent training/validation mismatch',data=rows);plt.close(fig)


if __name__=='__main__':
    main()
