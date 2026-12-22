"""Actual three-policy rollouts with a separate external camera for interpretation."""
from pathlib import Path
import argparse,json,csv
from functools import lru_cache
from dataclasses import fields
import h5py,numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg as ff
from world import World,Trial,N,DT
from frames import load_frames

BG='#101923';PANEL='#1B2938';INK='#F3F7FA';SUB='#ADC1CF'
COLORS=['#94C2FF','#E9AF64','#53E2B6']
SIZE=(1600,960)
CN=next((p for p in ('/System/Library/Fonts/STHeiti Medium.ttc',
                     '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc') if Path(p).is_file()),None)

@lru_cache(None)
def face(size,bold=False,zh=False):
    if CN and zh:return ImageFont.truetype(CN,size,index=1 if 'Heiti' in CN else 2)
    for file in ('/System/Library/Fonts/HelveticaNeue.ttc',
                 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'):
        try:return ImageFont.truetype(file,size,index=int(bold and 'ttc' in file))
        except OSError:pass
    return ImageFont.load_default(size=size)

def tr(cn,en):
    return cn if CN else en

def tx(d,x,y,s,size=22,color=INK,b=False,anchor='lm'):
    d.text((x,y),s,font=face(size,b,any(ord(v)>255 for v in s)),fill=color,anchor=anchor)

def select():
    import pandas as pd
    x=pd.read_csv('results/main.csv')
    x=x[(x.train_seed==17)&(x.replicate==0)&(x.pulse_N>0)]
    v=x.pivot(index='uid',columns='arm',values=['drop','recovered','preheld'])
    def choose(ok):
        pool=x[(x.arm=='C')&x.uid.isin(v.index[ok])].sort_values(['mass_g','mu'])
        if pool.empty:raise ValueError('No eligible example')
        return pool.iloc[(len(pool)-1)//2].uid
    held=v['preheld'].all(axis=1)
    a=choose(held&v['drop']['A']&v['drop']['B']&v['recovered']['C'])
    b=choose(held&v['drop']['C'])
    return [a[:-1]+'0',a,b]

def load_case(root,arm,seed,uid):
    src=root/f'{arm}{seed}'/uid
    record={}
    with np.load(src.with_suffix('.npz')) as f:
        info=json.loads(str(f['meta']))
        for k in ('state','truth','action'):record[k]=f[k]
    if src.with_suffix('.h5').is_file():
        with h5py.File(src.with_suffix('.h5')) as f:
            rgb=f['rgb'][:]; mono=f['mono'][:]
    else:rgb,mono=load_frames(arm,seed,uid)
    record.update(info=info,rgb=rgb,mono=mono)
    return record

def produce_external(sim,ren,r):
    spec=Trial(**{a.name:r['info'][a.name] for a in fields(Trial)})
    sim.reset(spec)
    c=mj.MjvCamera()
    mj.mjv_defaultCamera(c)
    c.type=mj.mjtCamera.mjCAMERA_FREE
    c.azimuth=74.
    c.distance=.183
    c.elevation=-23.
    c.lookat[:]=[.04,-.003,.041]
    views=[]
    for i,cmd in enumerate(r['action']):
        ren.update_scene(sim.d,camera=c)
        views.append(ren.render().copy())
        sim.advance(cmd)
    err=np.max(np.abs(r['truth'][:,:6]-np.array(sim.mark)[:,:6]))
    print(r['info']['uid'],r['info']['arm'],'max replay delta (mm)',err,flush=True)
    if err>.01:raise ValueError('External replay diverged. Run on original CPU with identical MuJoCo.')
    r['replay_error_mm']=float(err)
    r['views']=np.stack(views)

def panel(rows,idx,chapter,done=False):
    info=rows[0]['info'];t=idx*DT
    im=Image.new('RGB',SIZE,BG)
    d=ImageDraw.Draw(im)
    x0=32; W=500
    pulse=info['pulse_N']
    title=[tr('无扰动搬运','Clean transfer'),tr('相同外力下的恢复','Response to a matched pulse'),
           tr('恢复失败案例','Failed recovery')][chapter]
    tx(d,32,42,'0'+str(chapter+1),30,COLORS[2],True)
    tx(d,98,43,title,31,INK,True)
    side=f"{info['mass_g']} g    /    µ = {info['mu']:.2f}    /    "
    side+=f"{pulse:.2f} N   ·   200 ms" if pulse else tr('无外力','no pulse')
    tx(d,795,43,side,25,INK,False,'mm')
    tx(d,1566,42,f"t  {t:.2f} s    |    0.25×",24,SUB,False,'rm')
    for k,r in enumerate(rows):
        col=COLORS[k];x=x0+k*(W+18);meta=r['info']
        d.rounded_rectangle((x,92,x+W,847),14,fill=PANEL)
        tx(d,x+18,124,'ABC'[k],28,col,True)
        tx(d,x+64,124,['Vision','Vision + Touch','Vision + Touch + Recovery'][k],25,INK,True)
        im.paste(Image.fromarray(r['views'][idx]),(x+10,158))
        pos_y=462
        for left,label in [(12,tr('腕部 RGB','Wrist RGB')),(209,tr('左指灰度','Left mono')),(355,tr('右指灰度','Right mono'))]:
            tx(d,x+left,pos_y,label,18,SUB)
        im.paste(Image.fromarray(r['rgb'][idx]).resize((184,138),Image.Resampling.BICUBIC),(x+12,485))
        for j in (0,1):
            pad=Image.fromarray(r['mono'][idx,j]).convert('RGB').resize((138,138),Image.Resampling.BICUBIC)
            im.paste(pad,(x+204+j*146,485))
        b=0. if idx==0 else r['truth'][idx*5-1,5]
        if abs(b)<.05:b=0.
        act=r['action'][idx,2]
        tx(d,x+15,655,tr('高度变化','Height'),18,SUB)
        tx(d,x+111,655,f'{b:+.1f} mm',23,INK,True)
        tx(d,x+258,655,tr('目标开度','Target gap'),18,SUB)
        tx(d,x+367,655,f'{act:.2f} mm',23,col,True)
        # Show the full action on a common scale in every panel. Highlight pulse region.
        X=lambda i:x+16+468*i/(N-1)
        Y=lambda g:758-((g-23)/23)*66
        if pulse:
            d.rectangle((X(47),681,X(57),768),fill='#594434')
        for g in [25,30,40]:d.line((X(0),Y(g),X(N-1),Y(g)),fill='#38495B')
        points=[(X(i),Y(v)) for i,v in enumerate(r['action'][:,2])]
        d.line(points,fill='#617082',width=2)
        if idx:d.line(points[:idx+1],fill=col,width=4)
        d.line((X(idx),681,X(idx),768),fill=INK,width=2)
        d.ellipse((X(idx)-4,Y(act)-4,X(idx)+4,Y(act)+4),fill=col)
        status=tr('搬运中','Transport')
        if t<.25:status=tr('合拢','Closing')
        elif t<.70:status=tr('提起','Lifting')
        elif pulse and .94<=t<1.14:status=tr('向下扰动','Pulse on')
        elif t>1.4:status=tr('下放与释放','Lowering')
        if meta['first_drop_s'] and t>=meta['first_drop_s']:status=tr('掉落','Dropped')
        if done or t>=2.4:
            if meta['success']:status=tr('放置成功','Placed')
            elif not meta['drop']:status=tr('未完成','Not placed')
        tx(d,x+15,808,status,24,'#FF9385' if status in ('掉落','Dropped') else col,True)
        tx(d,x+W-15,808,tr('目标开度轨迹','Jaw command'),18,SUB,False,'rm')
    tx(d,32,887,tr('上图为外部复演。下图为策略输入相机的原始记录，A 组仅显示触觉供对照。','Top: replay. Below: saved sensor frames. A has no tactile input.'),21,INK)
    tx(d,32,928,tr('曲线为目标开度，阴影为外力作用时间。三组初始状态、物体和噪声种子一致。','Commanded opening and pulse window. Matched object, start and sampling seed.'),20,SUB)
    tx(d,1566,928,f"{info['uid']}   /   seed {info['train_seed']}",18,SUB,False,'rm')
    return im

def main(args):
    root=Path('val/main' if args.val else 'trials/main')
    uids=['val_04_00_0','val_04_00_1','val_06_00_1'] if args.val else select()
    dest=args.out
    dest.mkdir(exist_ok=True,parents=True)
    sim=World()
    history=[]
    with mj.Renderer(sim.m,276,480) as ren:
        video=None
        if not args.still:
            video=ff.write_frames(str(dest/'comparison.mp4'),SIZE,pix_fmt_in='rgb24',fps=25,
                codec='libx264',quality=None,macro_block_size=1,
                output_params=['-crf','16','-preset','fast','-movflags','+faststart'])
            video.send(None)
        try:
            for chapter,uid in enumerate(uids):
                if args.still and chapter!=1:continue
                rows=[load_case(root,a,17,uid) for a in 'ABC']
                for r in rows:
                    produce_external(sim,ren,r)
                    history.append({**r['info'],'replay_error_mm':r['replay_error_mm']})
                for i in range(N):
                    if args.still and i not in [52,65]:continue
                    im=panel(rows,i,chapter)
                    if i in (52,65):
                        im.save(dest/f'case{chapter+1}_{i}.png')
                        if chapter==1:
                            for k,r in enumerate(rows):
                                Image.fromarray(r['views'][i]).save(dest/f'view_{"ABC"[k]}_{i}.png')
                    if video:
                        pixels=im.tobytes()
                        for _ in range(2):video.send(pixels)
                if video:
                    for _ in range(25):video.send(pixels)
        finally:
            if video:video.close()
    (dest/'examples.json').write_text(json.dumps(history,indent=1))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--val',action='store_true')
    ap.add_argument('--still',action='store_true')
    ap.add_argument('--out',type=Path,default=Path('media'))
    main(ap.parse_args())
