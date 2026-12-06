"""Prefix-only temperature intervention at fixed weights, tokens and suffix temperature."""
import argparse,json,shutil
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from primitive_semantics_nli import Executor,ROOT,training_macros,apply_form,score
from language_regularisation.common.provenance import write_json,module_hash
from language_regularisation.analysis.figures import save_figure,use_headless
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
 torch.set_num_threads(2);torch.set_grad_enabled(False);ex=Executor(args.device);rng=np.random.default_rng(2026120314);x=rng.integers(0,100,(1024,20));cal=rng.integers(0,100,(256,20));base=ex.state(x);prior=json.loads((ROOT/'runs/primitive-semantics-flag-20261203-v1/summary.json').read_text());epsilon=prior['calibrated_epsilon'];tag=prior['tag_value']+1;marker=F.one_hot(torch.tensor(tag,device=ex.device),101)
 grid=[2.,1.5,1.,ex.d.config.temperature,.7,.6,.5,.4,.3,.2,.1,.05];rows=[];arrays={'input':x,'calibration':cal};macros=training_macros();suffixes={84:'P',56:'R2',179:'R4',475:'R5'}
 def logits(x,token):
  state=ex.state(x);h=ex.d.positions(state@ex.d.embedding);control=ex.d.control.embedding[ex.reverse[token]][None,None].expand(len(x),1,-1)
  for layer in ex.d.transition:h=layer(h,memory=control)
  return ex.d.readout(h)
 for prefix in [433,437]:
  raw=torch.cat([logits(x[s:s+128],prefix) for s in range(0,len(x),128)]);rawcal=logits(cal,prefix)
  for temperature in grid:
   state=(raw/temperature).softmax(-1);masses=1-state.max(-1).values;calmass=float((1-(rawcal/temperature).softmax(-1).max(-1).values).mean());modal=float((state.argmax(-1)==base.argmax(-1)).all(-1).float().mean())
   variants={'native_prefix':state,'fixed_tag_rescue':base*(1-epsilon)+marker*epsilon,'tag_at_current_mass':base*(1-calmass)+marker*calmass,'uniform_fixed_mass':base*(1-epsilon)+torch.ones_like(base)*(epsilon/101)}
   for suffix,task in suffixes.items():
    target=apply_form(x,macros[task])
    for condition,p in variants.items():
     pred=torch.cat([ex.step(p[s:s+128],suffix).argmax(-1) for s in range(0,len(x),128)]).cpu().numpy()-1
     arrays[f'{prefix}_{temperature:.9g}_{suffix}_{condition}']=pred;rows.append({'prefix':prefix,'temperature':temperature,'suffix':suffix,'task':task,'condition':condition,**score(pred,target),'native_mean_tail_mass':float(masses.mean()),'native_median_tail_mass':float(masses.median()),'calibration_tail_mass':calmass,'native_modal_input_preserved':modal,'suffix_temperature':ex.d.config.temperature})
 np.savez_compressed(args.output/'arrays.npz',**arrays);write_json(args.output/'summary.json',{'seed':2026120314,'weights_unchanged':module_hash(ex.d)==ex.hash,'fixed_epsilon':epsilon,'tag_integer':tag-1,'rows':rows,'source_sha256':checksum(__file__),'causal_scope':'Only prefix output softmax temperature changes. All model weights, hard programme tokens, query inputs and suffix temperature fixed. This is an inference intervention, not evidence for causes of training collapse.'});shutil.copy(__file__,args.output/'executed_source.py')
 plt=use_headless();fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
 for ax,prefix in zip(axes,[433,437]):
  for condition,style in [('native_prefix','-'),('fixed_tag_rescue','--'),('tag_at_current_mass',':'),('uniform_fixed_mass','-.')]:
   values=[np.mean([r['list_accuracy'] for r in rows if r['prefix']==prefix and r['temperature']==t and r['condition']==condition])*100 for t in grid];ax.plot(grid,values,style,marker='o',markersize=3,label=condition.replace('_',' '))
  ax.set_xscale('log');ax.invert_xaxis();ax.set_title(f'Prefix {prefix}');ax.set_xlabel('Prefix-state temperature (decreasing →)');ax.set_ylim(-2,105);ax.axvline(ex.d.config.temperature,color='grey',ls=':',lw=1)
 axes[0].set_ylabel('Permutation accuracy, mean over4 suffixes (%)');axes[1].legend(fontsize=7,loc='center left');save_figure(fig,args.output/'prefix-temperature',title='Hardening removes a control signal; retaining the calibrated flag restores execution',data=rows);fig.savefig(args.output/'prefix-temperature.png',bbox_inches='tight',dpi=200);plt.close(fig)
 print(json.dumps([r for r in rows if r['prefix']==433 and r['suffix']==84 and r['condition']=='native_prefix']))
if __name__=='__main__':main()
