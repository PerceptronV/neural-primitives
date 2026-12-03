"""Frozen fresh-bank verification of actual depth-two executable replacements."""
import json,shutil
import numpy as np,torch
from primitive_semantics_nli import ROOT,score
from primitive_semantics_replication import FullExecutor
from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import write_json,module_hash
out=ROOT/'runs/primitive-semantics-executable-phrasebook-20261203-v1';out.mkdir(exist_ok=False)
source=ROOT/'runs/nli-joint-library-20261203-v1/depth2/summary.json';summary=json.loads(source.read_text());mapping=summary['mapping'];assert mapping['18']==[189,189] and mapping['134']==[202,318] and mapping['437']==[433]
bank=ROOT/'runs/primitive-semantics-phrasebook-20261203-v1/predictions.npz';data=np.load(bank);sets={k:data[k] for k in ['iid','binary']};ckpt=ROOT/'runs/nli-4x512-gen01-int05-20261117-v1/training/best-id-diagnostic.pt'
conditions={'rotate6':([18],mapping['18'],6),'rotate9':([134],mapping['134'],9),'flag_then_rotate2':([437,0,0,56],[433,0,0,56],2),'flag_then_swap':([437,0,0,84],[433,0,0,84],None)}
write_json(out/'request.json',dict(mapping_source=str(source),mapping_sha256=checksum(source),bank_sha256=checksum(bank),checkpoint_sha256=checksum(ckpt),script_sha256=checksum(__file__),conditions=conditions,notes='Reuse fresh seed2026120374 bank, no fitting. Soft intermediate states; hard programme. Original mapping is behavioural replacement, not exact message reconstruction.'))
torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False;ex=FullExecutor(ckpt,'cuda:0');results={};arrays={**sets};audits=[]
for name,(original,replacement,shift) in conditions.items():
 results[name]={}
 for code in [original,replacement]:audits.append(ex.verify(sets['iid'][:8],code))
 for dist,x in sets.items():
  a=ex.execute(x,original);b=ex.execute(x,replacement);target=np.roll(x,-shift,axis=1) if shift is not None else x[:,np.arange(20)^1]
  arrays[name+'_'+dist+'_original']=a;arrays[name+'_'+dist+'_replacement']=b;results[name][dist]={'original_target':score(a,target),'replacement_target':score(b,target),'replacement_agreement':score(a,b),'changed_lists':int(np.any(a!=b,-1).sum())}
np.savez_compressed(out/'predictions.npz',**arrays);write_json(out/'summary.json',dict(conditions=results,official_forward_audits=audits,weights_unchanged=module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash));shutil.copy(__file__,out/'executed_source.py');print(json.dumps(results))
