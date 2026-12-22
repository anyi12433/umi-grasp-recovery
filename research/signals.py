"""Reconstruct synchronized 50 Hz display data and tactile contrast from real recordings.

Each sample at t contains the observed state and the target for [t, t+20 ms].
The tactile statistic is an image descriptor, not a pressure estimate.
"""
from pathlib import Path
import json,csv,time,hashlib
import h5py,numpy as np
from frames import CHUNK,restore_group,load_frames
N=130
FIELDS=('block_height_mm','block_x_mm','target_gap_mm','measured_gap_mm','pad_mask',
        'left_darkness','right_darkness','wrist_x_mm','wrist_z_mm')

def series(arm,seed,uid,ref,mono):
    path=Path('trials/main')/f'{arm}{seed}'/(uid+'.npz')
    with np.load(path) as f:
        meta=json.loads(str(f['meta']))
        lt=f['truth'][4:-1:5]
        action=f['action']
        measured=f['state']
    initial=np.array([0,0,meta['start'],meta['dx'],meta['dy'],0,0,0])
    obs=np.vstack([initial,lt])
    np.testing.assert_allclose(measured,obs[:,:3],atol=1e-8,rtol=0)
    ink=np.maximum(ref[None,None,:,:]-mono,0).sum(axis=(2,3))
    return np.column_stack([obs[:,5],obs[:,3],action[:,2],obs[:,2],obs[:,6],ink,obs[:,:2]]).astype('f')

def generate():
    order=json.load(open('plan/protocol.json'))['order']
    with h5py.File('data/demos.h5') as f:ref=f['gray_reference'][:].astype('i2')
    allsignals=np.zeros((len(order),N,len(FIELDS)),dtype=np.float32)
    start=time.monotonic()
    for i in range(len(order)//CHUNK):
        path=Path('frames')/f'frames_{i:02}.h5'
        with h5py.File(path) as h:
            for j,(seed,arm,uid) in enumerate(order[i*CHUNK:(i+1)*CHUNK]):
                _,mono=restore_group(h[f'{arm}{seed}/{uid}'])
                allsignals[i*CHUNK+j]=series(arm,seed,uid,ref,mono)
        print(path,round(time.monotonic()-start,2),flush=True)
    np.savez_compressed('results/signals.npz',data=allsignals,fields=FIELDS,order=np.array(order),time_s=np.arange(N)*.02)
    print('Stored',allsignals.shape,flush=True)

if __name__=='__main__':generate()
