"""Source-bound seed1 replication on an explicitly shared GPU allocation."""
import json, os, subprocess, sys, time
from pathlib import Path
from experiments.nli_paper_control.run import snapshot
from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import environment,write_json
ROOT=Path(__file__).resolve().parents[1]
cfg=json.loads((ROOT/'runs/nli-4x512-gen01-int05-20261117-v1/training/config.json').read_text())
cfg.update(seed=1,updates=63000,selection='Prospectively fixed 63000 updates, original 100000-update annealing clock',experiment='Independent seed1 primitive-semantics replication',interpretation='Fresh seed1; fixed63k primary endpoint chosen using historical seed0 ID only. Shared GPU explicitly authorised.')
path=ROOT/'configs/primitive_semantics/seed1_63k.json';write_json(path,cfg)
out=ROOT/'runs/primitive-semantics-seed1-20261203-v1';out.mkdir(exist_ok=False)
hashes=snapshot(out,path);write_json(out/'config.json',cfg)
data=ROOT/'runs/nli-paper-control-20261103-v1/dataset'
request={'config':cfg,'source_hashes':hashes,'environment':environment(),'data':str(data),'data_manifest_sha256':checksum(data/'manifest.json'),'resume_from':None,'lock_file':str(ROOT/'runs/.primitive-semantics-seed1-shared-gpu1.lock'),'allocation':'User-authorised GPU sharing with visual_nli; separate process lock'}
write_json(out/'request.json',request)
env=dict(os.environ,CUDA_VISIBLE_DEVICES=cfg['gpu_uuid'],PYTHONPATH=f'{out / "source"}:{out / "source/src"}',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
command=[sys.executable,'-m','experiments.nli_paper_control.run','worker','--output',str(out)]
with (out/'worker.log').open('w') as stream:
 p=subprocess.Popen(command,cwd=out/'source',env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
info={'pid':p.pid,'command':command,'output':str(out),'gpu_uuid':cfg['gpu_uuid'],'launched_unix':time.time()};write_json(out/'launch.json',info);print(info)
