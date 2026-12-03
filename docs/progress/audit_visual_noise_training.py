"""Independent paired endpoint and message-information audit of the noise intervention."""
from collections import Counter
import hashlib,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sources={}
def read(p):sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def entropy(counts):
 n=sum(counts);return -sum((v/n)*math.log2(v/n) for v in counts if v)
zero=ROOT/'runs/visual-nli-noiseless-hard-forward-20261203-v1';unit=ROOT/'runs/visual-nli-hard-forward-20261203-v1';cfg=read(zero/'config.json');baseline=read(unit/'config.json');assert cfg['gumbel_noise_scale']==0 and baseline.get('gumbel_noise_scale',1)==1
for key in ['modes','seeds','updates','batch_size','slots','vocabulary','learning_rate','warmup_updates','final_lr_ratio','gradient_clip','generator_temperature','interpreter_temperature','validation_interval','checkpoint_interval','hard_forward']:assert cfg[key]==baseline[key],key
manifest=read(Path(cfg['dataset'])/'manifest.json');new=read(zero/'confirmation-bank/manifest.json');assert new==read(unit/'confirmation-bank/manifest.json');pairs=read(zero/'bidirectional.json');assert pairs==read(unit/'bidirectional.json');parts={'old_id':manifest['splits']['val_id'],'old_ood':manifest['splits']['test_ood'],'bidirectional':pairs,'confirmation':new['rows']};records=[];messages=[]
for mode in cfg['modes']:
 for seed in cfg['seeds']:
  originals=read(unit/'models'/f'{mode}-seed{seed}'/'summary.json')
  for label,root in [('unit',unit),('zero',zero)]:
   cell=root/'models'/f'{mode}-seed{seed}';s=read(cell/'summary.json');assert s['updates']==24000 and not s['test_id_evaluated']
   for key in ['initial_hashes','noise_first64_sha256','order_sha256','updates','parameters']:assert s[key]==originals[key],key
   for part,rr in parts.items():
    p=cell/f'{part}.npz';sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();saved=read(cell/f'{part}.json');target=np.array([r['target'] for r in rr])
    with np.load(p) as a:
     assert np.array_equal(target,a['target'])
     for cond in ['hard','soft','no_code','shuffle']:
      hit=a[cond+'_predicted']==target;loss=a[cond+'_nll'];assert np.isfinite(loss).all();assert int(hit.sum())==saved[cond]['correct'];assert abs(float(loss.mean())-saved[cond]['nll'])<1e-5
      records.append(dict(mode=mode,generator_seed=seed,noise=label,partition=part,condition=cond,correct=int(hit.sum()),records=len(target),accuracy=float(hit.mean()),nll=float(loss.mean())))
     if part=='confirmation':
      goalids,ix=np.unique([r['goal'] for r in rr],return_index=True);codes=a['hard_codes'][ix];assert len(goalids)==512;cats=[tuple(new['images'][int(i)]['category']) for i in goalids];c=Counter(tuple(z) for z in codes);cc=Counter(cats);joint=Counter((cat,tuple(z)) for cat,z in zip(cats,codes));hz=entropy(c.values());hc=entropy(cc.values());hj=entropy(joint.values())
      assert all(cc[cat]==8 for cat in cc) and len(cc)==64
      messages.append(dict(mode=mode,generator_seed=seed,noise=label,all_slots_equal_fraction=float(np.all(codes==codes[:,:1],axis=1).mean()),mean_distinct_symbols=float(np.mean([len(set(z)) for z in codes])),message_entropy_bits=hz,category_information_bits=hz+hc-hj,within_category_entropy_bits=hj-hc,unique_messages=len(c),active_symbols=len(np.unique(codes)),bag_category_information_bits=entropy(Counter(tuple(sorted(z)) for z in codes).values())+hc-entropy(Counter((cat,tuple(sorted(z))) for cat,z in zip(cats,codes)).values())))
assert len(records)==192 and len(messages)==12
editrows=read(zero/'edit-trials.json');targets=np.array([r['target'] for r in editrows]);edits=[]
assert len(targets)==2304
for mode in cfg['modes']:
 for seed in cfg['seeds']:
  cell=zero/'models'/f'{mode}-seed{seed}';p=cell/'symbol-substitutions.npz';sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();saved=read(cell/'symbol-substitutions.json');rules=read(cell/'symbol-substitution-rules.json')
  for rule in rules.values():assert all(sum(context)%2==0 for context in rule['calibration_contexts'])
  with np.load(p) as a, np.load(cell/'edits.npz') as b:
   assert np.array_equal(a['target'],targets) and np.array_equal(b['target'],targets);assert np.array_equal(a['source_codes'],b['source_codes']) and np.array_equal(a['target_codes'],b['target_codes'])
   sources[str((cell/'edits.npz').relative_to(ROOT))]=hashlib.sha256((cell/'edits.npz').read_bytes()).hexdigest()
   for criterion in ['ordered','bag']:
    for group in ['all','id','ood_touch']:
     mask=np.array([group=='all' or r['group']==group for r in editrows]);values={'replacement_accuracy':float((a[criterion+'_predicted'][mask]==targets[mask]).mean()),'random_accuracy':float((a[criterion+'_random_predicted'][:,mask]==targets[None,mask]).mean()),'target_code_accuracy':float((b['target_code_predicted'][mask]==targets[mask]).mean()),'unchanged_accuracy':float((b['source_predicted'][mask]==targets[mask]).mean())}
     assert abs(values['replacement_accuracy']-saved[criterion][group]['accuracy'])<1e-12 and abs(values['random_accuracy']-saved[criterion][group]['random'])<1e-12
     edits.append(dict(mode=mode,generator_seed=seed,criterion=criterion,group=group,records=int(mask.sum()),**values))
(HERE/'visual-noise-training-audit.json').write_text(json.dumps(dict(passed=True,zero_noise_models=6,paired_control_models=6,records=records,messages=messages,edits=edits,sources_sha256=sources,scope='Fixed24k endpoints, paired initialisation/order/noise draws; frozen output audit. This tests noise within shared/pooled only, not architecture superiority over a zero-noise whole-message control.'),indent=2)+'\n')
print('Verified all6zero-noise and6paired unit-noise endpoints:192metrics and12message-information records')
