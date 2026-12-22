from demo import *

def check(tip):
    model, data = load(tip)
    assert model.nu==7
    for mm in [60,40,30.1,29.9]:
        for side in ('left','right'):
            data.joint(side+'_finger_joint').qpos[0]=(.083444-mm/1000)/2
        command(data,mm/1000)
        mj.mj_forward(model,data)
        obs = read(model,data)
        assert abs(obs['opening_m']*1000-mm)<1e-6
        for side in 'LR':
            assert (obs[side+'_normal_N']>0)==(mm<30)
            assert (obs[side+'_peak_depth_m']>0)==(mm<30)
            if mm<30:
                p=taxel_xyz(model,data,side)[depth(data,side)>0]
                assert (p[:,0]*(1 if side=='L' else -1)>.012).all()
    good=run(tip)
    weak=run(tip,True)
    assert good['placed'] and not weak['placed']
    assert weak['lift_mm']<3 and weak['unexpected_object_contacts']==[]
    return good,weak

if __name__=='__main__':
    print(json.dumps([check(tip) for tip in ['L10','L20']],indent=2))
