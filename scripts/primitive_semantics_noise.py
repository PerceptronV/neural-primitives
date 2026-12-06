"""Isolated generator-only Gumbel-scale counterfactual; shared source is unchanged."""
from __future__ import annotations
import argparse,copy,difflib,importlib.util,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from experiments.nli_paper_control import model,run
from experiments.nli_paper_control.data import learner_arrays,checksum
from language_regularisation.common.provenance import write_json,module_hash,environment,seed_for
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.training.core import BatchSchedule

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/nli-4x16-temp05-20261115-v5/training'
DATA=ROOT/'runs/nli-paper-control-20261103-v1/dataset'
GPU0='GPU-05a79d74-5dc9-0c31-ab89-4fb6ce5e279e'
ORIGINAL=model.channel_values

def install(scale):
    assert 0<scale<=1
    def generator_channel(logits,config,*,training):
        if scale==1 or not training or config.channel!='relaxed' or not config.sample_relaxed:
            return ORIGINAL(logits,config,training=training)
        probabilities=(logits/config.temperature).softmax(-1)
        values=F.gumbel_softmax(logits/scale,tau=config.temperature/scale,hard=False,dim=-1)
        return values,{'probabilities':probabilities}
    # This binding is used by NormalisedNLIProducer.from_embeddings only.
    # CategoricalConsumer calls its own sampler in unchanged consumers.py.
    model.channel_values=generator_channel

def configuration():
    cfg=json.loads((BASE/'config.json').read_text())
    cfg.update(generator_gumbel_noise_scale=.5,gpu_uuid=GPU0,
               experiment='Fresh seed0 4x16: generator Gumbel scale0.5 only',
               interpretation='Same historical seed0 config, initialisation, corpus, optimiser,100k clock and temperatures. Only generator Gumbel noise amplitude is halved; interpreter noise unchanged. Fixed endpoint; no sweep or OOD selection.',
               selection='fixed final100000 updates; best ID retained as development diagnostic only')
    return cfg

def audit(out):
    historical_environment=json.loads((BASE/'request.json').read_text())['environment']
    historical_launch=json.loads((BASE/'launch.json').read_text())
    current_environment=environment()
    write_json(out/'runtime-audit.json',{'historical_environment':historical_environment,'historical_worker_command':historical_launch['command'],'current_environment':current_environment,'current_executable':sys.executable,'current_cuda_runtime':torch.version.cuda,'python_torch_versions_match':all(historical_environment[k]==current_environment[k] for k in ['python','torch']),'literal_worker_executable_matches':historical_launch['command'][0]==sys.executable,'limitation':'Historical versions are launcher-recorded; worker command preserves the identical literal venv path. No historical worker-local version dump exists.'})
    oldpath=BASE/'source/experiments/nli_paper_control/model.py';spec=importlib.util.spec_from_file_location('historical_4x16_model',oldpath);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    cfg=configuration();torch.set_num_threads(1);pairs=[];source={}
    for name in ['experiments/nli_paper_control/model.py','src/language_regularisation/models/symbolic/shared/consumers.py','src/language_regularisation/models/symbolic/nli/producer.py','src/language_regularisation/models/symbolic/shared/channel.py','src/language_regularisation/training/core.py','experiments/nli_paper_control/data.py']:
        a=BASE/'source'/name;b=ROOT/name;source[name]={'historical_sha256':checksum(a),'current_sha256':checksum(b),'identical':a.read_bytes()==b.read_bytes()}
    install(1.)
    for module in [old,model]:
        torch.manual_seed(cfg['seed']);g,d=module.make_pair(SymbolicConfig(**cfg['model']),cfg['annealing']);g.train();d.train();parameters=list(g.parameters())+list(d.parameters());pairs.append((g,d,parameters,torch.optim.Adam(parameters,lr=cfg['learning_rate'])))
    hashes=[{'producer':module_hash(g),'consumer':module_hash(d)} for g,d,_,_ in pairs];assert hashes[0]==hashes[1]
    historical_hashes=json.loads((BASE/'initialisation.json').read_text())['fresh_hashes'];assert hashes[0]==historical_hashes
    x=torch.from_numpy(np.array(np.load(DATA/'train_fit.x.npy',mmap_mode='r')[:4])).long()+1;y=torch.from_numpy(np.array(np.load(DATA/'train_fit.y.npy',mmap_mode='r')[:4])).long()+1;rows=[]
    for i,step in enumerate([1,2,1000,10000,100000]):
        results=[]
        for module,(g,d,parameters,opt) in zip([old,model],pairs):
            torch.manual_seed(9900+i);module.set_temperatures(g,d,cfg['annealing'],step);opt.zero_grad(set_to_none=True);loss,_=module.objective(g,d,x,y,cfg['reuse_weight']);loss.backward();grads=[p.grad.clone() for p in parameters];torch.nn.utils.clip_grad_norm_(parameters,cfg['gradient_clip']);opt.step();results.append((loss.detach(),grads,[p.detach().clone() for p in parameters],torch.get_rng_state()))
        a,b=results;assert torch.equal(a[0],b[0]);assert all(torch.equal(u,v) for u,v in zip(a[1],b[1]));assert all(torch.equal(u,v) for u,v in zip(a[2],b[2]));assert torch.equal(a[3],b[3]);rows.append({'schedule_step':step,'loss':float(a[0]),'loss_gradients_adam_parameters_rng_bitwise_equal':True})
    # Show only noisy generator values change; noiseless diagnostics/evaluation and RNG consumption do not.
    logits=torch.randn(4,4,16);c=SymbolicConfig(**cfg['model']);torch.manual_seed(777);a,da=ORIGINAL(logits,c,training=True);ra=torch.get_rng_state();install(.5);torch.manual_seed(777);b,db=model.channel_values(logits,c,training=True);rb=torch.get_rng_state();assert torch.equal(da['probabilities'],db['probabilities']);assert torch.equal(ra,rb);assert not torch.equal(a,b)
    assert torch.equal(ORIGINAL(logits,c,training=False)[0],model.channel_values(logits,c,training=False)[0])
    write_json(out/'baseline-path-audit.json',{'source':source,'initial_hashes':hashes,'match_historical_seed0_initialisation':True,'controlled_updates':rows,'generator_noiseless_probabilities_and_eval_identical':True,'same_generator_rng_consumption':True,'interpreter_source_unchanged':source['src/language_regularisation/models/symbolic/shared/consumers.py']['identical'],'scale':.5,'source_sha256':checksum(__file__)})

def preflight(out,device):
    out.mkdir(parents=True,exist_ok=False);audit(out);cfg=configuration();write_json(out/'config.json',cfg);shutil.copy(__file__,out/'executed_source.py');torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(0);install(.5)
    g,d=model.make_pair(SymbolicConfig(**cfg['model']),cfg['annealing']);g=g.to(device);d=d.to(device);g.train();d.train();parameters=list(g.parameters())+list(d.parameters());opt=torch.optim.Adam(parameters,lr=cfg['learning_rate'])
    fit=learner_arrays(DATA,'train_fit',device);outer=learner_arrays(DATA,'train_outer_query',device);pool={k:torch.cat((fit[k],outer[k])) for k in ['x','y']};del fit,outer;schedule=BatchSchedule(len(pool['x']),cfg['batch_size'],seed_for('nli-paper-task-order',0));torch.cuda.reset_peak_memory_stats(device);times=[]
    for step in range(1,101):
        start=time.perf_counter();model.set_temperatures(g,d,cfg['annealing'],step);indices=schedule.next().to(device);x=pool['x'][indices].long()+1;y=pool['y'][indices].long()+1;opt.zero_grad(set_to_none=True);loss,_=model.objective(g,d,x,y,cfg['reuse_weight']);loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,cfg['gradient_clip'],error_if_nonfinite=True);opt.step();torch.cuda.synchronize(device);times.append(time.perf_counter()-start)
    report={'updates':100,'seconds':sum(times),'steady_seconds_per_update':float(np.mean(times[20:])),'steady_updates_per_second':1/float(np.mean(times[20:])),'projected100k_training_seconds':100000*float(np.mean(times[20:])),'peak_cuda_mib':torch.cuda.max_memory_allocated(device)/2**20,'final_loss':float(loss),'gradient_norm':float(norm),'device':device,'no_usable_checkpoint_saved':True,'shared_gpu_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader'],text=True)};write_json(out/'summary.json',report);print(json.dumps(report))

def launch(out):
    cfg=configuration();configpath=ROOT/'configs/primitive_semantics/4x16_generator_noise05.json';write_json(configpath,cfg);out.mkdir(parents=True,exist_ok=False);hashes=run.snapshot(out,configpath);destination=out/'source/scripts'/Path(__file__).name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy(__file__,destination);hashes[f'scripts/{Path(__file__).name}']=checksum(__file__);write_json(out/'config.json',cfg)
    request={'config':cfg,'source_hashes':hashes,'environment':environment(),'data':str(DATA),'data_manifest_sha256':checksum(DATA/'manifest.json'),'resume_from':None,'lock_file':str(ROOT/'runs/.primitive-semantics-noise05-shared-gpu0.lock'),'allocation':'Explicit sharedGPU0 counterfactual approved after resource preflight'};write_json(out/'request.json',request)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=cfg['gpu_uuid'],PYTHONPATH=f'{out / "source"}:{out / "source/src"}',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');command=[sys.executable,'-m','scripts.primitive_semantics_noise','worker','--output',str(out)]
    with (out/'worker.log').open('w') as stream:p=subprocess.Popen(command,cwd=out/'source',env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    info={'pid':p.pid,'command':command,'gpu_uuid':cfg['gpu_uuid'],'launched_unix':time.time()};write_json(out/'launch.json',info);print(json.dumps(info))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['preflight','launch','worker']);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');args=ap.parse_args();out=args.output.resolve()
    if args.command=='preflight':preflight(out,args.device)
    elif args.command=='launch':launch(out)
    else:
        write_json(out/'worker-runtime.json',{'pid':os.getpid(),'executable':sys.executable,'python':sys.version,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'environment':environment()})
        cfg=json.loads((out/'config.json').read_text());install(cfg['generator_gumbel_noise_scale']);run.worker(out)
if __name__=='__main__':main()
