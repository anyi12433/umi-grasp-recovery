"""Verify the archived study and rebuild its main statistics without rendering."""
from pathlib import Path
import hashlib,json,csv,sys,argparse
import numpy as np
import pandas as pd
import imageio_ffmpeg as ff
from audit import audit_data,audit_models
from design import SEEDS
from analysis import table,compare
from frames import restore_group
from restore import sha,N

def validate_sums(path):
    for entry in Path(path).read_text().splitlines():
        expected,name=entry.split(maxsplit=1)
        assert sha(name)==expected,name

def check():
    plan=json.loads(Path('plan/protocol.json').read_text())
    for path,digest in plan['hashes'].items():assert sha(path)==digest,path
    validate_sums('plan/window.sha256')
    w={p.split()[1]:p.split()[0] for p in Path('logs/evaluation.txt').read_text().splitlines()
       if len(p.split())==2 and p.split()[1].endswith('/step4000.pt')}
    assert len(w)==15
    for k,v in w.items():assert sha(k)==v,k
    print('Locked inputs, 15 checkpoint digests and exploratory protocol verified.',flush=True)
    audit_data()
    audit_models(SEEDS)
    for name,n in N.items():
        t=pd.read_csv(f'results/{name}.csv')
        assert len(t)==n,(name,len(t),n)
        keys=['arm','train_seed','uid']+(['diagnostic'] if name=='window' else [])
        assert not t.duplicated(keys).any(),name
    t=table('main')
    assert t.sort_values('order')[['train_seed','arm','uid']].values.tolist()==plan['order']
    assert t.groupby('arm')['drop'].sum().tolist()==[425,428,87]
    assert t.groupby('arm').recovered.sum().tolist()==[450,446,778]
    fresh=compare(t,(6,6))
    saved=pd.read_csv('results/differences.csv')
    # Floating point quantiles can differ in their final decimals between BLAS builds.
    pd.testing.assert_frame_equal(fresh,saved,atol=1e-7,rtol=1e-7)
    print('Recomputed paired intervals and verified all 18,000 validation, test and diagnostic rows.',flush=True)
    with np.load('results/signals.npz') as s:
        assert s['data'].shape==(5400,130,9)
        assert np.array_equal(s['order'],np.array(plan['order']))
    import h5py
    with h5py.File('media/recordings.h5') as f:
        assert len(f)==3
        for name in f:
            assert len(f[name])==3
            for trial in f[name]:restore_group(f[name][trial])
    for name,frames,duration in [('comparison',855,34.2),('demonstrations',570,22.8)]:
        n,d=ff.count_frames_and_secs(f'media/{name}.mp4')
        assert n==frames and abs(d-duration)<.04,(n,d)
    assert Path('output/pdf/GraspRecovery.pdf').read_bytes()[:5]==b'%PDF-'
    assert Path('media/explorer.html').stat().st_size>1_000_000
    print('Films, recorded source excerpts, aligned signals and report present.',flush=True)
    if Path('results/window_telemetry.tar').is_file():
        validate_sums('results/telemetry.sha256')
        validate_sums('frames/sha256.txt')
        validate_sums('frames/validation.sha256')
        print('Full edition checks passed, including the per-batch digests of all observation and trajectory archives.')
    else:print('Compact edition checks passed. Full trajectories and full-frame shards are separate.')
if __name__=='__main__':check()
