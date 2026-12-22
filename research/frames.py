"""Lossless raw-frame archive with temporal uint8 differences. No trained codec."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import h5py

CHUNK=360

def digest(a):
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()

def save_set(sub,path,order,root='trials/main'):
    with h5py.File(path.with_suffix('.tmp'),'w') as dest:
        dest.attrs['codec']='uint8 first frame, then per-channel uint8 differences modulo 256'
        dest.attrs['hz']=50
        dest.attrs['offset']=order
        for seed,arm,uid in sub:
            part=f'{arm}{seed}/{uid}'
            raw=Path(root)/(part+'.h5')
            if not raw.with_suffix('.npz').is_file():
                raise FileNotFoundError('Missing paired observation trace: '+str(raw))
            group=dest.create_group(part)
            with h5py.File(raw,'r') as src:
                for k in ['rgb','mono']:
                    a=src[k][:]
                    expected=(130,96,128,3) if k=='rgb' else (130,2,96,96)
                    assert a.shape==expected and a.dtype==np.uint8
                    diff=np.empty_like(a)
                    diff[0]=a[0]
                    np.subtract(a[1:],a[:-1],out=diff[1:])
                    ds=group.create_dataset(k,data=diff,chunks=(26,*diff.shape[1:]),
                                            compression='gzip',compression_opts=3)
                    ds.attrs['sha256']=digest(a)
    path.with_suffix('.tmp').replace(path)

def restore_group(group,verify=True):
    images=[]
    for k in ('rgb','mono'):
        ds=group[k]
        a=ds[:]
        np.cumsum(a,axis=0,dtype=np.uint8,out=a)
        if verify and digest(a)!=ds.attrs['sha256']:raise ValueError(group.name+'/'+k)
        images.append(a)
    return tuple(images)

def load_frames(arm,seed,uid,folder='frames'):
    part=f'{arm}{seed}/{uid}'
    val=uid.startswith('val_')
    raw=Path('val/main' if val else 'trials/main')/(part+'.h5')
    if raw.exists():
        with h5py.File(raw) as f:return f['rgb'][:],f['mono'][:]
    if val:
        with h5py.File(Path(folder)/'validation.h5') as f:return restore_group(f[part])
    order=json.loads(Path('plan/protocol.json').read_text())['order']
    n=order.index([int(seed),arm,uid])//CHUNK
    path=Path(folder)/f'frames_{n:02}.h5'
    if not path.exists() and Path('media/recordings.h5').exists():
        with h5py.File('media/recordings.h5') as f:
            if part in f:return restore_group(f[part])
    with h5py.File(path) as f:return restore_group(f[part])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['pack','verify','list'])
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=15)
    p.add_argument('--out',type=Path,default=Path('frames'))
    args=p.parse_args()
    args.out.mkdir(exist_ok=True)
    order=json.loads(Path('plan/protocol.json').read_text())['order']
    for n in range(args.start,args.end):
        tick=time.monotonic()
        path=args.out/f'frames_{n:02}.h5'
        sub=order[n*CHUNK:(n+1)*CHUNK]
        assert len(sub)==CHUNK
        if args.mode=='pack' and not path.exists():
            save_set(sub,path,n*CHUNK)
        if args.mode=='verify':
            with h5py.File(path) as f:
                for seed,arm,uid in sub:restore_group(f[f'{arm}{seed}/{uid}'])
        print(args.mode,path,path.stat().st_size,round(time.monotonic()-tick,1),flush=True)

if __name__=='__main__':main()
