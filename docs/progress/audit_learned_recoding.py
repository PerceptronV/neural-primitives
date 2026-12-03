"""Independent finite-information and saved-curve audit of learnt lossless recoding."""
from pathlib import Path
import hashlib,json
import numpy as np
from audit_meta_evidence import language_statistics
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sources={}
def read(p):
 p=Path(p);sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def hashfile(p):sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
base=ROOT/'runs/meta-structure-learned-bijection-20261203-v1';assert read(base/'status.json')['stage']=='complete';assert read(base/'report/verification.json')['passed'];protocol=read(base/'protocol.json');records=[];languages=[];remaps=[]
for parent in [0,1]:
 root=base/f'parent{parent}';cfg=read(root/'config.json');assert read(root/'training-verification.json')['passed'];mapping=np.array(read(root/'permutation.json')['mapping']);assert np.array_equal(np.sort(mapping),np.arange(256));assert np.array_equal(mapping[np.argsort(mapping)],np.arange(256))
 baseline=Path(cfg['baseline_acquisition']);random=Path(protocol['random_controls'][parent]);learned=root/'acquisition';manifest=read(Path(cfg['dataset'])/'manifest.json');rows={'old_id':manifest['splits']['val_id'],'old_ood':manifest['splits']['test_ood'],'bidirectional':read(baseline/'bidirectional.json')}
 old=np.load(baseline/'original-codes.npy');new=np.load(learned/'original_learned-codes.npy');valid=(old>=0).all(1);assert np.all(valid|(old==-1).all(1));assert np.array_equal(old[~valid],new[~valid]);ids=old[valid]@np.array([64,16,4,1]);newids=new[valid]@np.array([64,16,4,1]);assert np.array_equal(mapping[ids],newids)
 remaps.append(dict(parent=parent,changed_all=int((mapping!=np.arange(256)).sum()),observed_ids=len(np.unique(ids)),changed_observed_ids=int((mapping[np.unique(ids)]!=np.unique(ids)).sum()),changed_valid_rows=int((ids!=newids).sum()),valid_rows=len(ids)))
 originalstats=language_statistics(baseline,'original',manifest,rows)
 for condition,folder,codename in [('identity',baseline,'original'),('random',random,'original_scrambled'),('learned',learned,'original_learned')]:
  stats=language_statistics(folder,codename,manifest,rows)
  for key in ['message_entropy_bits','category_information_bits','within_category_entropy_bits']:
   assert abs(stats[key]-originalstats[key])<1e-12
  for split in rows:
   for key in ['conditional_entropy_nats','oracle_accuracy']:assert abs(stats['partitions'][split][key]-originalstats['partitions'][split][key])<1e-12
  languages.append(dict(parent=parent,condition=condition,**stats));hashfile(folder/f'{codename}-codes.npy')
  for seed in cfg['assessment_seeds']:
   cell=folder/'learners'/f'{codename}-{seed}';s=read(cell/'summary.json');orig=read(baseline/'learners'/f'original-{seed}'/'summary.json');assert s['initial_consumer_hash']==orig['initial_consumer_hash'] and s['order_sha256']==orig['order_sha256'];assert read(cell/'status.json')['stage']=='complete'
   curve=read(cell/'curve.json');assert [r['updates'] for r in curve]==cfg['assessment_ages'];assert curve[-1]['updates']==16384
   for r in curve:
    p=cell/f"predictions-{r['updates']}.npz";hashfile(p)
    with np.load(p) as a:
     for split,rr in rows.items():
      target=np.array([row['target'] for row in rr]);assert np.array_equal(a[split+'_target'],target);hit=a[split+'_predicted']==target;nll=a[split+'_nll'].astype(np.float64);assert np.isfinite(nll).all();assert int(hit.sum())==r[split]['correct'];assert abs(nll.mean()-r[split]['nll'])<1e-10
      records.append(dict(parent=parent,condition=condition,consumer_seed=seed,updates=r['updates'],partition=split,accuracy=float(hit.mean()),nll=float(nll.mean()),correct=int(hit.sum()),records=len(target)))
assert len(records)==486
(HERE/'learned-recoding-audit.json').write_text(json.dumps(dict(passed=True,learned_cells=6,comparative_cells=18,records=records,languages=languages,remappings=remaps,sources_sha256=sources,scope='All final maps and paired assessments retained; empirical information/floors exact; two parents, one learned outer seed per parent, three nested D.'),indent=2)+'\n')
print('Verified6learnt +12control curves,486partition metrics and exact finite-information invariance')
