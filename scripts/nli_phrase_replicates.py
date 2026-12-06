"""Train missing seed-by-schedule cells for matched 60k phrasebook comparisons."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import write_json

ROOT = Path(__file__).resolve().parents[1]
GPU = 'GPU-56feab46-0cb2-c004-f96d-cbf569729df0'
OLD = ROOT/'runs'
SCHEDULES = {
    'g01_d05': ('nli-4x512-gen01-int05-20261117-v1/training', 0.1, 0.5),
    'g05_d05': ('nli-paper-gumbel-20261103-v2/training', 0.5, 0.5),
    'g05_d01': ('nli-fresh-int01-seed0-20261204-v1/gen05_int01/training', 0.5, 0.1),
    'g01_d01': ('nli-fresh-int01-seed0-20261204-v1/gen01_int01/training', 0.1, 0.1),
}


def read(path):
    return json.loads(path.read_text())


def checkpoint(out, schedule, seed):
    if seed == 0:
        return OLD/SCHEDULES[schedule][0]/'recovery-060000.pt'
    if schedule == 'g01_d05' and seed == 1:
        return OLD/'primitive-semantics-seed1-20261203-v1/recovery-060000.pt'
    return out/'training'/f'{schedule}_s{seed}'/'recovery-060000.pt'


def supervisor(out):
    ref = OLD/SCHEDULES['g01_d05'][0]
    source = out/'trainer'
    request = read(ref/'request.json')
    for rel, digest in request['source_hashes'].items():
        dest = source/rel
        dest.parent.mkdir(exist_ok=True, parents=True)
        if checksum(ref/'source'/rel) != digest:
            raise ValueError(f'Archived source mismatch: {rel}')
        shutil.copyfile(ref/'source'/rel, dest)
    (source/'runs').symlink_to(OLD, target_is_directory=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, PYTHONPATH=f'{source}:{source}/src',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for name, (_, g, d) in SCHEDULES.items():
        for seed in range(3):
            path = checkpoint(out,name,seed)
            if path.parent.parent != out/'training':
                assert path.is_file()
                continue
            cfg = read(ref/'config.json')
            cfg.update(seed=seed, updates=60000, gpu_uuid=GPU,
                       experiment=f'Matched 60k phrasebook {name}, seed {seed}',
                       selection='Fixed update 60000 on the original 100000-update annealing clock',
                       interpretation='Independent seed repeat for unsupervised phrase discovery')
            cfg['annealing']['producer']['end'] = g
            cfg['annealing']['interpreter']['end'] = d
            cfg['annealing']['source'] = 'Matched endpoints on the 100k exponential clock'
            config_file = source/'configs/nli_paper_control'/f'{name}_s{seed}.json'
            write_json(config_file, cfg)
            run = path.parent
            key = run.name
            write_json(out/'training-status.json',dict(phase='launching',cell=key))
            subprocess.run([sys.executable,'-m','experiments.nli_paper_control.run','launch',
                            '--config',str(config_file),'--data',request['data'],'--output',str(run)],
                           cwd=source,env=env,check=True)
            pid = read(run/'launch.json')['pid']
            write_json(out/'training-status.json',dict(phase='training',cell=key,pid=pid))
            while not (run/'exit.json').exists():
                cmd = Path(f'/proc/{pid}/cmdline')
                if not cmd.exists() or str(run).encode() not in cmd.read_bytes():
                    if (run/'exit.json').exists():
                        break
                    raise RuntimeError(f'Missing worker {key}')
                time.sleep(5)
            assert read(run/'exit.json')['exit_code']==0 and read(run/'status.json')['updates']==60000
            assert read(run/'initialisation.json')['resume_from'] is None and path.exists()
            while str(pid) in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                                        '--format=csv,noheader'],text=True).split():
                time.sleep(1)
    write_json(out/'training-status.json',dict(phase='complete',cells=12))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    out=parser.parse_args().output.resolve()
    try:
        supervisor(out)
    except BaseException as error:
        write_json(out/'training-failure.json',dict(error=repr(error)))
        raise
