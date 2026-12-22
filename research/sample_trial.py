"""Run one or more paired conditions from scratch, using a chosen seed, no expert."""
import argparse,json
from pathlib import Path
import numpy as np,h5py,torch
from design import eval_cases,SEEDS
from rollout import Agent,simulate
from world import World
from qa_rollouts import validate,export

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=SEEDS,default=17)
    p.add_argument('--uids',nargs='+',default=['test_19_00_0','test_19_00_1','test_18_00_1'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    cases={v.uid:v for v in eval_cases('test')+eval_cases('val')}
    if not all(u in cases for u in args.uids):p.error('Use valid test/validation UIDs from the design')
    args.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    w=World(True)
    scores=[]
    try:
        for a in 'ABC':
            name=f'{a}{args.seed}'
            path=args.out/name
            path.mkdir()
            agent=Agent(Path('weights')/name/'step4000.pt',w.cam.gray_background,args.device,use_graph=False)
            for uid in args.uids:
                r,record=simulate(w,agent,cases[uid],True)
                with h5py.File(path/f'{uid}.h5','w') as f:
                    for k in ('rgb','mono'):f.create_dataset(k,data=record.pop(k),compression='gzip',compression_opts=1)
                r.update(step=4000,variant='sample')
                fn=path/f'{uid}.npz'
                np.savez_compressed(fn,meta=json.dumps(r),**record)
                row=validate(fn,True)
                scores.append(row)
                print(name,uid,'lifted',row['lifted'],'drop',row['drop'],'complete',row['success'],
                      'recovery',row['recovered'],'end error mm',round(row['xy_error'],4),flush=True)
    finally:w.close()
    export(scores,args.out/'summary.csv')
if __name__=='__main__':main()
