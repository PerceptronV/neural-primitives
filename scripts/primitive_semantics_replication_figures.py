"""Matched-probe composition figure for the historical and fixed-endpoint models."""
import json
from pathlib import Path
import numpy as np
from primitive_semantics_nli import ROOT
from language_regularisation.analysis.figures import save_figure,use_headless
from language_regularisation.common.provenance import write_json
from experiments.nli_paper_control.data import checksum

sources={'seed0':ROOT/'runs/primitive-semantics-replication-methodcheck-20261203-v2',
         'seed1':ROOT/'runs/primitive-semantics-seed1-semantics-20261203-v2'}
out=ROOT/'runs/primitive-semantics-figures-20261203-v1';rows=[];bindings={}
for name,path in sources.items():
    s=json.loads((path/'summary.json').read_text());r=json.loads((path/'request.json').read_text());bindings[name]={'summary_sha256':checksum(path/'summary.json'),'checkpoint_sha256':r['checkpoint_sha256']}
    for subset in ['all','competent']:
        selected=[v for v in s['composition']['rows'] if subset=='all' or v['eligible']]
        for condition in ['soft','boundary_hard','every_token_hard']:
            count=sum(round(v[condition]['list_accuracy']*128) for v in selected);total=128*len(selected)
            rows.append({'model':name,'subset':subset,'condition':condition,'correct':count,'queries':total,'pairs':len(selected),'accuracy':count/total})
np.testing.assert_array_equal(np.load(sources['seed0']/'predictions.npz')['composition_input'],np.load(sources['seed1']/'predictions.npz')['composition_input'])
plt=use_headless();fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True);conditions=['soft','boundary_hard','every_token_hard'];labels=['Soft state','Hard at complete\nprogramme boundaries','Hard after\nevery symbol']
for ax,subset,title in zip(axes,['all','competent'],['All 529 operation pairs','441 calibration-competent pairs']):
    for j,(name,label) in enumerate([('seed0','Seed 0: selected at 63k'),('seed1','Seed 1: fixed at 63k')]):
        values=[100*next(r['accuracy'] for r in rows if r['model']==name and r['subset']==subset and r['condition']==c) for c in conditions];x=np.arange(3)+(j-.5)*.34;ax.bar(x,values,.34,label=label)
        for a,b in zip(x,values):ax.text(a,b+1,f'{b:.2f}',ha='center',fontsize=8)
    ax.set_xticks(range(3),labels,fontsize=9);ax.set_title(title);ax.set_ylim(0,110)
axes[0].set_ylabel('Exact composed-output accuracy (%)');handles,names=axes[0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False)
save_figure(fig,out/'cross-seed-composition',title='Complete task programmes compose well in both models; individual-symbol hardening does not',data=rows);fig.savefig(out/'cross-seed-composition.png',dpi=200,bbox_inches='tight');plt.close(fig)
write_json(out/'cross-seed-composition-audit.json',{'sources':bindings,'same128_probe_inputs':True,'scope':'Oracle-labelled composition diagnostic on a matched input bank; both models retain H/T failures. Not programme search or universal continuation closure. Historical model was selected using ID validation; seed1 endpoint was prospectively fixed.'})
