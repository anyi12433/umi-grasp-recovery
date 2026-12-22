"""Offline UMI + VT01 pick and place. No device or network access."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import mujoco as mj

HERE = Path(__file__).resolve().parent

def load(tip='L10'):
    model = mj.MjModel.from_xml_path(str(HERE/'sim'/f'{tip}.xml'))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data

def command(data, gap_m, x_m=0., z_m=0.):
    """Absolute free-wrist offsets in world axes, neutral opening in metres."""
    if not 0 <= gap_m <= .083444:
        raise ValueError('Opening must be between 0 and 0.083444 m')
    data.actuator('fingers_actuator').ctrl[0] = (.083444-gap_m)/2
    data.actuator('gripper_joint_x_act').ctrl[0] = x_m
    data.actuator('gripper_joint_z_act').ctrl[0] = z_m

def trajectory(t, gap):
    def ramp(start, duration=.35):
        u = min(1.,max(0., (t-start)/duration))
        return u*u*(3-2*u)
    opening = .083444 + (gap-.083444)*ramp(.05,.30) + (.061-gap)*ramp(1.90,.25)
    return opening, .080*ramp(.95), .040*(ramp(.45)-ramp(1.40))

def depth(data, side):
    # For our custom mesh the first block contains depths. Do not use the
    # two remaining channels as velocities on this mesh.
    return data.sensor('depth_'+side).data.reshape(3,-1)[0].copy()

def taxel_xyz(model, data, side):
    """Return mesh positions in the VT01 shoulder frame in metres."""
    g = data.geom('surface_'+side)
    b = data.body('vt_'+side)
    k = model.geom_dataid[g.id]
    start = model.mesh_vertadr[k]
    verts = model.mesh_vert[start:start+model.mesh_vertnum[k]]
    return (verts@g.xmat.reshape(3,3).T+g.xpos-b.xpos)@b.xmat.reshape(3,3)

def read(model, data):
    """Report only object-vs-pad loads. Tangential speed uses privileged state."""
    out = dict(time_s=data.time, opening_m=float(np.linalg.norm(
        data.site('face_L').xpos-data.site('face_R').xpos)))
    for axis,x in zip('xyz',data.body('block').xpos):
        out['block_'+axis+'_m'] = float(x)
    obj = model.geom('object').id
    for side in 'LR':
        pad = model.geom('pad_'+side).id
        normal, shear, speed = 0.,0.,0.
        for i,c in enumerate(data.contact):
            if set(c.geom)!={obj,pad} or c.efc_address<0:
                continue
            wrench = np.zeros(6)
            mj.mj_contactForce(model,data,i,wrench)
            normal += wrench[0]
            shear += np.linalg.norm(wrench[1:3])
            J = np.empty((2,3,model.nv))
            for k,geom in enumerate((obj,pad)):
                mj.mj_jac(model,data,J[k],None,c.pos,model.geom_bodyid[geom])
            vel = (J[0]-J[1])@data.qvel
            if wrench[0]>1e-6:
                speed = max(speed,np.linalg.norm(c.frame.reshape(3,3)[1:]@vel))
        out[side+'_normal_N'] = float(normal)
        out[side+'_sum_tangent_N'] = float(shear)
        out[side+'_peak_slide_m_s'] = float(speed)
        out[side+'_peak_depth_m'] = float(depth(data,side).max())
    return out

def run(tip='L10',weak=False,output=None,frame=None):
    m,d = load(tip)
    gap = .0298 if weak else .027
    rows, samples, unexpected = [], [], set()
    for step in range(2401):
        cmd = trajectory(d.time,gap)
        command(d,*cmd)
        if step%10==0:
            mj.mj_forward(m,d)
            row = read(m,d)
            row['target_opening_m'] = cmd[0]
            rows.append(row)
            samples.append([depth(d,s) for s in 'LR'])
            if frame is not None:
                frame(m,d,row)
        if step==2400:
            break
        mj.mj_step(m,d)
        for c in d.contact:
            if m.geom('object').id in c.geom:
                names={m.geom(int(g)).name for g in c.geom}
                unexpected.update(names-{'table','object','pad_L','pad_R'})
    if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
        raise RuntimeError('Simulation warning or nonfinite state')
    final = d.body('block').xpos
    error = np.linalg.norm(final[:2]-d.site('goal').xpos[:2])
    rise = max(r['block_z_m'] for r in rows)-rows[0]['block_z_m']
    summary = dict(mujoco=mj.mj_versionString(),tip=tip,grip='weak' if weak else 'nominal',
        taxels_per_tip=len(samples[0][0]),lift_mm=round(1000*rise,2),
        final_xy_error_mm=round(1000*float(error),2),
        unexpected_object_contacts=sorted(unexpected),
        placed=bool(rise>.03 and error<.003 and abs(final[2]-.012)<.001 and
                    max(rows[-1][s+'_normal_N'] for s in 'LR')<1e-6 and not unexpected))
    if output is not None:
        dest=Path(output)/f"{tip}_{summary['grip']}"
        dest.mkdir(parents=True,exist_ok=True)
        with (dest/'trace.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(dest/'depth.npz',time_s=[r['time_s'] for r in rows],
            xyz_m=np.array([taxel_xyz(m,d,s) for s in 'LR']),depth_m=np.array(samples,dtype=np.float32))
        (dest/'result.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tip',choices=['L10','L20'],default='L10')
    parser.add_argument('--weak',action='store_true')
    parser.add_argument('--out',default='runs')
    args=parser.parse_args()
    print(json.dumps(run(args.tip,args.weak,args.out),indent=2))
