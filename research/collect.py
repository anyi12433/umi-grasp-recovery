"""Deterministic, privileged teacher generates a fixed matched demonstration bank."""
from dataclasses import fields
import hashlib,json,time,os
from pathlib import Path
import h5py
from expert import *
from design import training_pairs
from OpenGL import GL

DATA=Path('data')
def collect():
    cases=json.loads((DATA/'teacher_selection.json').read_text())
    out=DATA/'demos.h5'
    if out.exists():
        raise FileExistsError(out)
    t=time.monotonic()
    manifest=[]
    w=World(True)
    try:
        with h5py.File(out.with_suffix('.tmp'),'w') as f:
            f.attrs.update(renderer=GL.glGetString(GL.GL_RENDERER).decode(),mujoco=mj.mj_versionString(),
                dt_s=DT, fovy_deg=54., state='x_mm,z_mm,measured_opening_mm',
                action='target_x_mm,target_z_mm,command_opening_mm',
                truth='x_mm,z_mm,gap_mm,block_x_mm,block_y_mm_plus3,block_z_mm_minus12,pad_mask,fz_N',
                label_dt_s=.004, optics=json.dumps(asdict(w.cam.cfg)))
            f['gray_reference']=w.cam.gray_background
            f['time_s']=np.arange(N)*DT
            f['label_time_s']=(1+np.arange(N*5))*.004
            for j,(entry,pair) in enumerate(zip(training_pairs(),cases,strict=True)):
                spe,speed,gap,swap=entry
                assert bool(pair[1])==swap
                for feedback,meta in enumerate(pair[:2]):
                    if meta is None: continue
                    spec=Trial(**{field.name:meta[field.name] for field in fields(Trial)})
                    assert (spec.mass_g,spec.mu,spec.seed)==(spe.mass_g,spe.mu,spe.seed)
                    row,data=teach(w,spec,meta['speed'],meta['base_gap'],bool(feedback),save=True)
                    assert row['success'] and (not feedback or (row['recovered'] and row['reacted_after'])), row
                    group=f.create_group(spec.uid)
                    row['index']=j
                    row['arms']='C' if feedback else ('AB' if swap else 'ABC')
                    group.attrs['metadata']=json.dumps(row)
                    for k,v in data.items():
                        group.create_dataset(k,data=v,compression='gzip',compression_opts=1)
                    group.attrs['sha256']=hashlib.sha256(b''.join(data[k].tobytes() for k in ('rgb','mono','state','action','truth'))).hexdigest()
                    row['sha256']=group.attrs['sha256']
                    manifest.append(row)
                if (j+1)%10==0:
                    print(j+1,len(manifest),'elapsed',round(time.monotonic()-t,2),flush=True)
                    f.flush()
            assert len(manifest)==140
    finally:
        w.close()
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=1))
    out.with_suffix('.tmp').rename(out)
    print('done',len(manifest),out.stat().st_size,flush=True)

if __name__=='__main__':collect()
