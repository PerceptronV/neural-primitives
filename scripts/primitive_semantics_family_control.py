"""No-neural-network baseline for the compiler's explicit algebraic task family."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
from primitive_semantics_nli import ROOT,DATA,normal_form,apply_form
from language_regularisation.common.provenance import write_json
from experiments.nli_paper_control.data import checksum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();args.output.mkdir(exist_ok=False,parents=True)
 base=ROOT/'runs/primitive-semantics-search-20261203-v1';request=json.loads((base/'request.json').read_text());records=request['historical']+[{'index':i,'partition':'independent'} for i in range(200)];arrays={p:{k:np.load(DATA/f'{p}.{k}.npy',mmap_mode='r') for k in ['x','y']} for p in ['test_id','test_ood']};arrays['independent']=dict(np.load(base/'independent-data.npz'));result=[]
 for ordinal,row in enumerate(records):
  a=arrays[row['partition']];x=np.array(a['x'][row['index']]);y=np.array(a['y'][row['index']]);tick=time.perf_counter();form=normal_form(x[:3],y[:3]);pred=apply_form(x[3:],form);result.append({'ordinal':ordinal,**row,'fit':form,'correct':int(np.all(pred==y[3:],-1).sum()),'queries':3,'prediction':pred.tolist(),'seconds':time.perf_counter()-tick})
 write_json(args.output/'records.json',result);write_json(args.output/'summary.json',{'rows':[{'partition':p,'correct':sum(r['correct'] for r in result if r['partition']==p),'queries':sum(r['queries'] for r in result if r['partition']==p)} for p in ['test_ood','test_id','independent']],'source_sha256':checksum(__file__),'interpretation':'Fits arbitrary position permutation plus global mod100 offset directly from support I/O. No neural model, learned library, evaluator labels or querytargets in fitting. This strong family bias can itself solve the benchmark; neural compiler comparisons measure constrained learned-library reachability, not a generic competitive method.'});shutil.copy(__file__,args.output/'executed_source.py');print((args.output/'summary.json').read_text())
if __name__=='__main__':main()
