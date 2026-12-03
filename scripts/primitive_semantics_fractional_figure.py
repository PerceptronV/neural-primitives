"""Figure-only rendering of the audited arithmetic protocol, with exact scopes."""
import json
from pathlib import Path
from language_regularisation.analysis.figures import save_figure,use_headless
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'runs/primitive-semantics-seed1-fractional-20261203-v1';rows=json.loads((out/'independent-audit.json').read_text())['rows'];request=json.loads((out/'request.json').read_text());order=request['conditions']+['analytic_equal_blur_twice']
labels=['Native 31,31','Hard intermediate','Retain only offsets +2 / +3','Fixed 50:50 intermediate','Calibrated global mixture','Per-value soft kernel','Per-value hard kernel','Learned kernel, linear twice','Ideal 50:50 blur, linear twice']
plt=use_headless();fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True)
for ax,key,title in zip(axes,['list_accuracy','mean_target_probability'],['Exact-list agreement (%)','Mean target-value probability (%)']):
 values=[100*next(r[key] for r in rows if r['distribution']=='iid' and r['condition']==c) for c in order];ax.barh(range(len(order)),values,color=['#397aa6']*8+['#777777']);ax.set_yticks(range(len(order)),labels,fontsize=9);ax.set_xlim(0,111);ax.set_xlabel(title);ax.grid(axis='y',visible=False)
 for i,v in enumerate(values):ax.text(v+1,i,f'{v:.2f}',va='center',fontsize=8)
axes[0].invert_yaxis();fig.text(.5,-.1,'1,024 fresh IID lists. Binary and constant-input failures are retained in the accompanying data.\nAn ideal linear blur already predicts +5 by argmax; nonlinear execution further concentrates the probability.',ha='center',fontsize=9)
save_figure(fig,out/'fractional-protocol',title='Fresh IID inputs: soft arithmetic supports correct outputs and nonlinear execution sharpens them',data=rows);fig.savefig(out/'fractional-protocol.png',dpi=200,bbox_inches='tight');plt.close(fig)
