"""Supervise the two GPU-sharing workers and verify their matched full-length pilot."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from language_regularisation.common.provenance import write_json


def read(path):
    return json.loads(path.read_text())


def verify_pair(out, life, cfg):
    arms = cfg.get('arms', ['reset','full'])
    if arms == ['reset']:
        row = read(out/'reset'/f'lifetime-{life:03d}.json')
        assert row['outer_gradient_norm'] > 0 and row['validation_queries'] == 16 * cfg['batch']
        if life == 1:
            write_json(out/'pilot-verified.json', dict(rows=[row]))
        else:
            prev = read(out/'reset'/f'lifetime-{life-1:03d}.json')
            assert prev['generator_final'] == row['generator_initial']
            assert prev['reader_initial'] != row['reader_initial']
        return
    rows = [read(out/arm/f'lifetime-{life:03d}.json') for arm in arms]
    assert rows[0]['reader_initial'] == rows[1]['reader_initial']
    if life == 1:
        assert rows[0]['generator_initial'] == rows[1]['generator_initial']
        assert rows[0]['generator_final'] != rows[1]['generator_final']
        for field in ['mean_query_nll','query_exact','validation_nll','validation_correct']:
            assert rows[0][field] == rows[1][field], field
        with np.load(out/'reset/curve-001.npz') as a, np.load(out/'full/curve-001.npz') as b:
            for k in ['nll','correct']:
                assert a[k].shape == (cfg['horizon'],) and np.array_equal(a[k],b[k])
        write_json(out/'pilot-verified.json',dict(rows=rows, gradient_check=read(out/'full/gradient-check.json')))
    else:
        for row,arm in zip(rows,arms,strict=True):
            prev=read(out/arm/f'lifetime-{life-1:03d}.json')
            assert prev['generator_final']==row['generator_initial']
            assert prev['reader_initial']!=row['reader_initial']


def supervise(root, out, config_name):
    source=out/'source'
    config=source/'configs/nli_paper_control'/config_name
    cfg=read(config)
    gpu=cfg['gpu_uuid']
    children={}
    with (root/'runs'/f'.nli-{gpu}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        if gpu in apps.splitlines():
            raise RuntimeError('Requested GPU is occupied')
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=f'{source}:{source}/src',
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
        try:
            for arm in cfg.get('arms', ['reset','full']):
                arm_dir=out/arm
                arm_dir.mkdir()
                with (arm_dir/'worker.log').open('x') as log:
                    children[arm]=subprocess.Popen([sys.executable,str(source/'scripts/nli_reset_meta.py'),
                        '--arm',arm,'--config',str(config),'--model-config',
                        str(source/'configs/nli_paper_control'/cfg.get('model_config','compose_4x512_gen01_int05_v6.json')),
                        '--out',str(arm_dir),'--data',str(root/'runs/nli-paper-control-20261103-v1/dataset')],
                        env=env,cwd=source,stdout=log,stderr=subprocess.STDOUT)
            pids={arm:p.pid for arm,p in children.items()}
            write_json(out/'status.json',dict(phase='first 2500-step lifetime',pids=pids,supervisor=os.getpid()))
            for life in range(1,cfg['lifetimes']+1):
                while not all((out/a/f'lifetime-{life:03d}.json').exists() for a in children):
                    for arm,child in children.items():
                        if child.poll() is not None and not (out/arm/f'lifetime-{life:03d}.json').exists():
                            raise RuntimeError(f'{arm} exited at lifetime {life}, code {child.returncode}')
                    time.sleep(2)
                verify_pair(out,life,cfg)
                write_json(out/'status.json',dict(phase='training',verified_lifetimes=life,pids=pids))
            for child in children.values():
                assert child.wait()==0
            write_json(out/'status.json',dict(phase='complete',verified_lifetimes=cfg['lifetimes']))
        except BaseException:
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                child.wait()
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--config',default='fresh_reset_meta_2500.json')
    args=parser.parse_args()
    try:
        supervise(args.root,args.output,args.config)
    except BaseException as error:
        write_json(args.output/'failure.json',dict(error=repr(error)))
        write_json(args.output/'status.json',dict(phase='failed',error=repr(error)))
        raise
