"""Matched teacher recordings for collection QA. Separate from policy evaluation."""
from pathlib import Path
import json,h5py,imageio_ffmpeg as ff
import numpy as np
from PIL import Image,ImageDraw
import mujoco as mj
from world import World,N,DT
from replay_video import produce_external,tx,tr,SIZE,INK,PANEL,BG,SUB,COLORS

def load_pair(f,info):
    paired=[]
    for i,uid in enumerate((info['uid'].removesuffix('_recovery'),info['uid'])):
        g=f[uid]
        z={k:g[k][:] for k in ('rgb','mono','action','state','truth')}
        z['info']=json.loads(g.attrs['metadata'])
        z['info']['arm']='recovery' if i else 'normal'
        x=z['truth']
        z['slip']=np.r_[0,(x[:,1]-x[:,5])[4:-1:5]]
        paired.append(z)
    return paired

def frame(pair,i,k):
    im=Image.new('RGB',SIZE,BG)
    draw=ImageDraw.Draw(im)
    t=i*DT
    meta=pair[1]['info']
    start,end,respond=meta['onset'],meta['onset']+.2,meta['act_time']
    title=[tr('中位滑移示例','Median slip'),tr('最大滑移示例','Largest slip')][k]
    tx(draw,32,43,'0'+str(k+1),30,COLORS[2],True)
    tx(draw,96,43,tr('教师示范','Teacher')+'   /   '+title,30)
    tx(draw,865,43,f"{meta['mass_g']} g     µ = {meta['mu']:.2f}     {meta['pulse_N']:.2f} N",25,SUB,False,'mm')
    tx(draw,1568,43,f"t   {t:.2f} s    |    0.25×",23,SUB,False,'rm')
    for j,r in enumerate(pair):
        x=32+779*j
        accent=COLORS[2*j]
        draw.rounded_rectangle([x,89,x+757,830],14,fill=PANEL)
        tx(draw,x+20,125,tr('受扰恢复示范','Recovery demonstration') if j else tr('正常搬运示范','Nominal demonstration'),27,accent,True)
        phase=tr('无扰动','Clean')
        if j:
            if t<start:phase=tr('扰动前','Before pulse')
            elif t<respond:phase=tr('外力作用','Downward pulse')
            elif t<respond+.04:phase=tr('收紧夹爪','Closing')
            elif t<1.55:phase=tr('保持夹持','Holding')
            else:phase=tr('下放与释放','Lower and release')
        if t>2.32:phase=tr('放置成功','Placed')
        tx(draw,x+738,125,phase,21,INK,False,'rm')
        im.paste(Image.fromarray(r['views'][i]),(x+18,160))
        im.paste(Image.fromarray(r['rgb'][i]).resize((224,168),Image.Resampling.BICUBIC),(x+514,160))
        for side in (0,1):
            tip=Image.fromarray(r['mono'][i,side]).convert('RGB').resize((102,102),Image.Resampling.BICUBIC)
            im.paste(tip,(x+520+114*side,334))
        tx(draw,x+20,463,tr('外部复演','External replay'),18,SUB)
        tx(draw,x+621,463,tr('腕部 RGB 和左右指灰度','Wrist RGB + L/R mono'),18,SUB,False,'mm')
        vals=[(r['action'][:,2],24,46,tr('目标开度','Target gap'),21),
              (r['slip'],-1,6,tr('相对下滑','Relative slip'),191)]
        for idx,(sig,lo,hi,label,_) in enumerate(vals):
            y=514+151*idx
            tx(draw,x+21,y,label,20,INK)
            v=sig[i] if abs(sig[i])>.005 else 0.
            tx(draw,x+731,y,f'{v:.2f} mm',24,accent,True,'rm')
            X=lambda n:x+64+665*n/129
            Y=lambda v:y+105-69*(min(max(lo,v),hi)-lo)/(hi-lo)
            if j:draw.rectangle([X(start/DT),y+28,X(end/DT),y+114],fill='#584537')
            for tick in ([25,35,45] if idx==0 else [0,2,4,6]):
                draw.line([X(0),Y(tick),X(129),Y(tick)],fill='#3A5060')
                tx(draw,x+49,Y(tick),str(tick),15,SUB,False,'rm')
            points=[(X(n),Y(v)) for n,v in enumerate(sig)]
            draw.line(points,fill='#657582',width=2)
            if i:draw.line(points[:i+1],fill=accent,width=4)
            if j:draw.line([X(respond/DT),y+28,X(respond/DT),y+114],fill=COLORS[1],width=2)
            draw.line([X(i),y+28,X(i),y+114],fill=INK,width=2)
            if idx:
                for n in (0,25,50,75,100,125):tx(draw,X(n),803,f'{n*DT:.1f}s',16,SUB,False,'mm')
    tx(draw,32,871,tr('两侧起点与物体一致。右侧阴影为向下扰动，橙线标示教师开始收紧的时刻。','Matched starts. Shading shows the pulse, orange marks the start of tightening.'),21)
    tx(draw,32,916,tr('下滑量为夹爪相对物体的竖直位移，仅用于生成示范和评估。','Vertical slip is used only by the teacher and evaluator.'),20,SUB)
    tx(draw,1568,916,meta['uid'],19,SUB,False,'rm')
    return im

def main():
    recs=sorted((r for r in json.load(open('data/manifest.json')) if r['feedback']),key=lambda v:v['peak_slip_mm'])
    cases=[recs[19],recs[-1]]
    root=Path('media')
    root.mkdir(exist_ok=True)
    sim=World()
    log=[]
    with h5py.File('data/demos.h5') as dataset,mj.Renderer(sim.m,276,480) as ren:
        writer=ff.write_frames(str(root/'demonstrations.mp4'),SIZE,pix_fmt_in='rgb24',fps=25,codec='libx264',
               quality=None,macro_block_size=1,output_params=['-crf','16','-preset','fast','-movflags','+faststart'])
        writer.send(None)
        try:
            for k,meta in enumerate(cases):
                pair=load_pair(dataset,meta)
                for r in pair:
                    produce_external(sim,ren,r)
                    log.append(dict(uid=r['info']['uid'],replay_error_mm=r['replay_error_mm']))
                for i in range(N):
                    im=frame(pair,i,k)
                    if i==round(meta['act_time']/DT)+2:im.save(root/f'demo{k+1}.png')
                    last=im.tobytes()
                    for _ in range(2):writer.send(last)
                for _ in range(25):writer.send(last)
        finally:writer.close()
    (root/'demo_examples.json').write_text(json.dumps(log,indent=1))

if __name__=='__main__':main()
