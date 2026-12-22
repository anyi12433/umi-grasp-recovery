"""Build the illustrated Chinese research report directly from the released summaries."""
import base64,io,math,html,sys,json
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from PIL import Image
from frames import load_frames

R=Path('results')
OUT=Path('output/pdf')
OUT.mkdir(parents=True,exist_ok=True)
A,B,C='#265e9c','#ab5614','#007464'
colors=[A,B,C]
def read(key):
    return pd.read_csv(R/(key+'.csv'))
main=read('main');overall=read('overall').set_index('arm')
rates=read('rates').set_index(['arm','condition'])
est=read('differences').set_index('contrast')
stress=read('stress').set_index(['variant','arm'])
diag=read('diagnostics').set_index('contrast')
seeds=[17,41,83,109,137]
tag=['Vision','Vision + Touch','Vision + Touch + Recovery']
tr=read('training')
sigs=np.load(R/'signals.npz')['data']
pages=[]
def pct(n,total):return f'{100*n/total:.2f}%'
def sign(v,d=2):return f'{v:+.{d}f}'.replace('-','−')
def ci(r,d=2,kind=''):
    return sign(r['lo'+kind],d)+' 至 '+sign(r['hi'+kind],d)
def pg(label,title,dek,body,src='',front=False):
    n=len(pages)+1
    h='h1' if front else 'h2'
    pages.append(f'''<section id="p{n}" class="sheet"><div class="mast"><b>UMI &nbsp; / &nbsp; L10</b><span>抓取与恢复 &nbsp; · &nbsp; MUJOCO 4.1 &nbsp; / &nbsp; 仿真研究</span></div>
    <div class="body"><div class="kicker">{label}</div><{h}>{title}</{h}><p class="{'lead' if front else 'dek'}">{dek}</p>{body}</div>
    <div class="footer"><span>{src}</span><b>{n:02} &nbsp; / &nbsp; @N@</b></div></section>''')
def img(src):
    if isinstance(src,(str,Path)):blob=Path(src).read_bytes()
    else:
        mem=io.BytesIO()
        if isinstance(src,np.ndarray):src=Image.fromarray(src)
        src.save(mem,format='PNG')
        blob=mem.getvalue()
    return '<img alt="" src="data:image/png;base64,'+base64.b64encode(blob).decode()+'">'
def table(h,rows,cl='',em=()):
    body=''
    for i,row in enumerate(rows):
        body+=('<tr class="em">' if i in em else '<tr>')+''.join(f'<td>{v}</td>' for v in row)+'</tr>'
    return f'<table class="{cl}"><thead><tr>'+''.join(f'<th>{v}</th>' for v in h)+'</tr></thead><tbody>'+body+'</tbody></table>'
def stack(rows):
    return ''.join('<div class="stack"><div>'+name+'</div><div>'+d+'</div></div>' for name,d in rows)
def note(txt,warn=False):return '<div class="callout'+(' warning' if warn else '')+'">'+txt+'</div>'
def tile(data):return '<div class="grid3 equal">'+''.join(f'<div class="tile"><strong>{v}</strong>{k}</div>' for v,k in data)+'</div>'
def key(entries):
    return '<div class="chartkey">'+''.join(f'<span><i style="background:{color}"></i>{title}</span>' for color,title in entries)+'</div>'
def badge(a):return f'<span class="badge {a}">{a}</span>'
def fig(body,cap):return f'<figure>{body}<figcaption>{cap}</figcaption></figure>'
def anchor(url,text):return f'<a href="{url}">{text}</a>'
def get_sig(a,uid):
    row=main[(main.arm==a)&(main.train_seed==17)&(main.uid==uid)].iloc[0]
    return sigs[row.order]
@lru_cache(None)
def record(arm='C',uid='test_19_00_1'):
    return load_frames(arm,17,uid)
def svg(w,h,body):return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">{body}</svg>'
def line(x1,y1,x2,y2,c='#cfdddf',sw=1):
    return f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" fill="none" stroke="{c}" stroke-width="{sw}"/>'
def rect(x,y,w,h,c,r=0):return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{c}"/>'
def text(x,y,t,anchor='middle',sty=''):
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" style="{sty}">{t}</text>'
def path(points,c,sw=2,dash=''):
    pts=' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
    return f'<polyline fill="none" stroke="{c}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash or "none"}" points="{pts}"/>'
def pulse_figure():
    W,H=676,140
    X=lambda t:43+t/2.6*614
    Y=lambda y:98-58*y/1.05
    v=rect(X(.94),28,X(1.14)-X(.94),70,'#f9e7cb')
    for a,b,label,c in [(0,.238,'合拢','#b7cfda'),(.238,.68,'抬升','#c2dfda'),(.68,1.36,'搬运','#91cfc1'),(1.36,1.82,'下放','#c2dfda'),(1.82,2.08,'松开','#b7cfda'),(2.08,2.6,'结束','#e9f1f3')]:
        v+=rect(X(a),0,X(b)-X(a)-1,23,c,2)+text((X(a)+X(b))/2,16,label)
    v+=line(X(0),Y(0),X(2.6),Y(0))
    v+=path([(X(t),Y(1.05*math.sin(math.pi*(t-.94)/.2)**2)) for t in np.linspace(.94,1.14,61)],B,2.7)
    v+=text(X(1.22),48,'向下峰值 1.05 N','start','font-weight:600;fill:#a05011;font-size:13px')
    v+=text(X(1.22),69,'持续 200 ms，冲量 0.105 N·s','start')
    v+=text(34,43,'1.05','end')+text(34,101,'0','end')
    for t in [0,.4,.7,.94,1.14,1.5,1.9,2.3,2.6]:
        v+=line(X(t),100,X(t),105,'#9ab0b4')+text(X(t),119,t)
    v+=text(656,135,'仿真时间 / s','end')
    return svg(W,H,v)
def hero():
    y=est.loc['RQ1'];z=est.loc['RQ2']
    heads=''
    for a,label,w in [('A','Vision','掉落'),('B','Vision + Touch','掉落'),('C','含恢复示范','保持夹持')]:
        heads+=f'<div class="shot"><b>{badge(a)} {label}</b>{img("media/view_"+a+"_65.png")}<div class="between"><span>{w}</span><span>指令 {get_sig(a,"test_19_00_1")[65,2]:.2f} mm</span></div></div>'
    rows=[]
    for j,a in enumerate('ABC'):
        t=overall.loc[a];p=rates.loc[(a,'pulse')]
        rows.append([badge(a)+tag[j],f'{t["drop"]:.0f} / 1,800',f'{t.drop_pct:.2f}%',f'{p.recovered:.0f} / 900',f'{p.recovery_pct:.2f}%'])
    pg('研究摘要 &nbsp; / &nbsp; 抓取、搬运、放置','双指触觉与抓取恢复',
       '在本次刚体仿真中，只增加双指灰度图像没有降低总掉落率。在相同训练预算下，加入恢复示范使受扰后的任务成功率从 49.56% 提高到 86.44%。',
       f'''<div class="grid2 hero">
       <div><label>RQ1　增加触觉后的掉落率变化</label><div class="v">{sign(y.diff_pp)} <sup>个百分点</sup></div><small>B − A　95% 区间 {ci(y)}</small></div>
       <div><label>RQ2　加入恢复示范后的恢复率变化</label><div class="v">{sign(z.diff_pp)} <sup>个百分点</sup></div><small>C − B　95% 区间 {ci(z)}</small></div></div>
       <h3>同一次向下扰动，三组策略的反应</h3>'''+
       fig('<div class="grid3">'+heads+'</div>',
       '图 1　79 g、μ = 0.38，外力峰值 1.05 N。画面位于 1.30 s，取自同一起点和种子 17 的动作复演。C 已收紧夹爪，随后成功放置。外部相机只供观察。')+
       '<h3>5,400 次配对测试</h3>'+table(['策略','总掉落次数','掉落率','扰动后完成','恢复率'],rows,'tight',em=(2,))+
       '<p class="footnote">每组 900 次无扰动、900 次有扰动。36 个未参与训练的质量与摩擦系数组合，每个组合有 5 个初始状态和 5 个训练种子。区间按物体组合进行配对重采样。</p>'+
       note('<b>结论范围</b>　C 组在 778 次恢复中有 564 次出现明确收紧。其余 214 次在无明显收紧时也完成了任务。恢复示范和接触反馈共同起作用的程度，需要结合第 7–10 页的对照判断。')+
       '<p class="footnote">实验使用 UMI L10 仿真夹爪、腕部 RGB 和合成双指灰度图。示范来自仿真控制器。未测试实物硬件、柔性包装或损伤。</p>',
       '汇总数据　results/overall.csv · rates.csv · differences.csv',True)
def physics():
    pg('01 &nbsp; / &nbsp; 实验设计','只改变质量与接触摩擦，保持外观一致',
       '橙色方块外形固定为 30 × 24 × 24 mm。夹爪从方块上方开始，沿 x 方向搬运至 80 mm 处并松开。所有组使用同一个 MuJoCo L10 模型。','''
       <h3>按物理参数划分对象</h3>'''+
       table(['划分','质量 / g','指垫与物体的摩擦系数 μ','组合数'],[
           ['训练','40、55、70、85、100','0.34、0.42、0.50、0.58、0.66','25'],
           ['验证','47、74、94','0.36、0.49、0.61','9'],
           ['测试','43、51、63、79、90、104','0.32、0.38、0.46、0.54、0.62、0.70','36']],'tight left',em=(2,))+
       '<p>每一行采用质量与摩擦的全部交叉组合，两类参数在三个集合中都没有重合。质量与惯量同比例调整。按 '+anchor('https://mujoco.readthedocs.io/en/4.1.0/modeling.html#contact-parameters','MuJoCo 材料优先级')+' 同时设置双指和方块的滑动摩擦系数，核对首次接触的实际取值。桌面的有效摩擦保持不变。</p>'+
       '<h3>标准扰动施加于物体质心</h3>'+
       fig(pulse_figure(),'图 2　上条表示教师示范的大致阶段。策略独立选择运动和释放时刻。曲线为向下力的大小，世界坐标系 Fz = −1.05 sin²(πu) N，其中 u = (t − 0.94) / 0.20，仅在 0 &lt; u &lt; 1 时有效。')+
       '<p>仿真每 1 ms 积分，每 4 ms 取区间中点的力并更新夹爪目标，每 20 ms 采集图像和重新规划。每回合 2.60 s，共 130 次决策、650 条物理记录。各次扰动均核对起始位置、50 个非零力采样点和总冲量。</p>'+
       '<h3>用训练对象选定扰动强度</h3>'+
       table(['峰值','无外力','0.75 N','1.05 N','1.35 N'],[
       ['固定开度教师','24 / 25','18 / 25','11 / 25','6 / 25'],['反馈教师','25 / 25','25 / 25','24 / 25','21 / 25']],'tight')+
       '<p class="footnote">表中为完成数。预实验共 200 回合，每个组合使用固定起点。1.05 N 可产生足够多的失稳案例，反馈教师又能完成其中大部分，故选作共同主扰动。</p>'+
       note('<b>配对方式</b>　每个测试组合使用 5 个起点，方块初始 x 偏移 ±0.7 mm、y 偏移 ±1 mm，开度 40–44 mm。配对的两种外力条件和三组策略使用相同起点与扩散噪声种子。'),
       '实验设计　design.py · world.py · data/pilot.json · protocol.md')
def observation():
    rgb,mono=record()
    frames=[0,36,46,50,57,65]
    grid='<div class="imggrid" style="grid-template-columns:55px repeat(6,1fr)"><span>时间</span>'
    grid+=''.join(f'<span>{i*.02:.2f} s</span>' for i in frames)
    for label,stream in [('腕部',rgb),('左指',mono[:,0]),('右指',mono[:,1])]:
        grid+=f'<span class="label">{label}</span>'+''.join(img(stream[i]) for i in frames)
    grid+='</div>'
    pg('02 &nbsp; / &nbsp; 传感器与示范','策略能从双指灰度图中看到什么',
       '腕部相机观察方块和夹爪。两枚指尖相机显示接触区域的明暗变化。下方截帧取自同一回合，每列三路传感器同步记录，没有对单帧做自适应增强。',
       fig(grid,'图 3　C 组，79 g、μ = 0.38，种子 17。0.92 s 可见接触暗斑，1.00 s 暗斑明显减弱，随后重新出现。图中为原始灰度，分析时另存空载参考。')+
       '<h3>从几何穿透深度生成合成图像</h3>'+
       '<p>腕部相机向指尖倾斜 30°，垂直视场 54°，记录 128 × 96 RGB。每指采用 L10 曲面上的 1,665 个采样点。把 '+anchor('https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#sensor-tactile','MuJoCo tactile')+' 提供的法向穿透深度投影至 96 × 96 的内部相机，按曲面面积加权平滑，用局部压入与周边形变差控制灰度衰减。</p>'+
       '<p class="footnote">曲面与灰度近似参考 '+anchor('https://danfergo.github.io/geltip-sim/','GelTip')+' 和 '+anchor('https://linchangyi1.github.io/9DTact/','9DTact')+'。这里未标定实体传感器，也未实现 '+anchor('https://arxiv.org/abs/2511.11456','SimTac')+' 的完整形变与成像模型。纯切向滑动若不改变法向分布，可能无法被观察到。</p>'+
       '<h3>配对采集 100 条正常示范和 40 条恢复示范</h3>'+
       stack([('正常示范','25 种组合各采 4 条。教师按轨迹提起约 40 mm，再搬运、下放和松开。正常目标开度为 28.10 mm，100 g / μ = 0.34 的四条使用 27.72 mm。'),
              ('恢复示范','在指定的 40 个相同起点加入外力。训练扰动开始于 0.74–1.24 s，峰值 0.34–1.81 N。教师检测到相对下滑超过 0.36 mm 后，在 40 ms 内将目标开度缩至 25 mm。'),
              ('输入隔离','只有教师能使用真实物体位姿判定下滑。网络看不到物体参数、扰动标识、外力、全局时刻、滑移量和最终标签。')])+
       note('<b>开度的含义</b>　控制目标是夹爪在无载条件下的期望开度。受力时实测开度可大于该值。训练的是在掉落前调整夹持，未包含掉到桌面后的重新抓取。'),
       '传感与示范　tactile_rgb.py · world.py · expert.py · collect.py · data/demos.h5')
def train_curve():
    x=lambda t:51+600*(t-100)/3900
    y=lambda z:13+130*(math.log10(.35)-math.log10(z))/(math.log10(.35)-math.log10(.00035))
    v=''
    for z in [.3,.1,.03,.01,.003,.001,.0005]:
        v+=line(51,y(z),651,y(z))+text(43,y(z)+4,str(z),'end')
    for t in [100,500,1000,1500,2000,2500,3000,3500,4000]:v+=text(x(t),164,f'{t:,}')
    for arm,c in zip('ABC',colors):
        for seed in seeds:
            s=tr[(tr.arm==arm)&(tr.seed==seed)]
            v+='<g opacity=".23">'+path([(x(row.steps),y(row.mse)) for row in s.itertuples()],c,1)+'</g>'
        v+=path([(x(k),y(z)) for k,z in tr[tr.arm==arm].groupby('steps').mse.median().items()],c,2.15,'5 3' if arm=='B' else '')
    return svg(676,172,v)
def policy():
    pg('03 &nbsp; / &nbsp; 匹配训练','三组策略共享网络与优化预算',
       '三组都控制腕部 x、z 方向的相对目标和夹爪的绝对目标开度。腕部 y 与姿态目标固定。每组训练 5 个随机种子，共 15 个模型，只使用第 4,000 步的最终 EMA 权重。',
       table(['策略','腕部与本体状态','双指图像','正常示范','恢复示范','总条数'],[
           [badge('A')+'Vision','有','屏蔽','100','0','100'],
           [badge('B')+'Vision + Touch','有','有','100','0','100'],
           [badge('C')+'Vision + Touch + Recovery','有','有','60','40','100']],'tight',em=(2,))+
       '<p class="footnote">A 和 B 使用完全相同的 100 条记录。C 只在事先指定的 40 个位置换入配对示范，物体、初值、速度和扰动前动作相同。A 的触觉残差恒为零，保留相同网络与参数规模。</p>'+
       '<h3>每 20 ms 重新规划一次</h3>'+
       '''<div class="steps"><div><b>1　取最近 4 帧</b>覆盖 60 ms。腕部图降采样至 64 × 48。用空载参考减去双指灰度并对齐，每指取 48 × 48 接触区。</div><div><b>2　融合条件</b>两路卷积编码与实测 x、z、开度历史及差分合并，调制三个 FiLM 残差块。</div><div><b>3　预测 8 个目标</b>DDIM 采样 8 步，对 4 个噪声样本的结果取均值。限幅后只执行首个目标，再观测。</div></div>'''+
       '<p>采用 '+anchor('https://diffusion-policy.cs.columbia.edu/','Diffusion Policy')+' 的条件动作扩散思路，自行实现紧凑网络和 '+anchor('https://arxiv.org/abs/2010.02502','DDIM')+' 采样。训练使用 64 级余弦噪声、直接预测干净动作并最小化归一化的均方误差。预测窗口 160 ms，部署时没有教师轨迹跟随。</p>'+
       tile([('1,587,624','每个模型的可学习参数'),('4,000 × 128','步数与每批序列数'),('3 × 10⁻⁴','AdamW 初始学习率上限')])+
       '<h3>训练损失随更新步数变化</h3>'+
       fig(key([(A,'A  视觉'),(B,'B  视觉与触觉'),(C,'C  加入恢复示范')])+train_curve(),
       '图 4　纵轴为对数刻度，横轴为更新步数。浅色为每个种子的百步平均损失，深色为组内中位数。末段中位数 A 0.000558、B 0.000550、C 0.001568。C 含不同的监督动作，训练误差不能直接用于策略排名。')+
       note('<b>验证集</b>　每组在 9 个独立组合上执行 180 次。三组无扰动均完成 90/90，受扰后分别完成 40/90、40/90、80/90。验证结果与下页的测试结果分开计数。'),
       '训练　policy.py · train.py · rollout.py · results/training.csv · weights/*/loss.jsonl')
def primary():
    rows=[]
    for a in 'ABC':
        for k,label in [('clean','无扰动'),('pulse','有扰动')]:
            z=rates.loc[(a,k)]
            rows.append([badge(a)+label,int(z.no_lift),int(z['drop']),f'{z.drop_pct:.2f}%',int(z.other_fail),int(z.success),f'{z.completion_pct:.2f}%'])
    contrasts=[]
    for name,label in [('RQ1','B − A　总掉落'),('RQ2','C − B　扰动恢复'),
                       ('drop_clean','B − A　无扰动掉落'),('drop_pulse','B − A　有扰动掉落'),
                       ('C_B_drop_pulse','C − B　有扰动掉落')]:
        r=est.loc[name];contrasts.append([label,int(r.n),sign(r.diff_pp),ci(r),int(r.only_x),int(r.only_y)])
    pg('04 &nbsp; / &nbsp; 主结果','加入恢复示范后，净增 332 次恢复',
       '同一起点和种子下，B 与 C 都恢复成功 446 次，只有 C 成功 332 次，只有 B 成功 0 次，两组都未恢复 122 次。只增加触觉的 B 组与 A 组总掉落数接近。',
       '<h3>每行 900 回合，失败按互斥类别计数</h3>'+
       table(['组别与条件','未提起','掉落','掉落率','其他失败','完成','完成率'],rows,'tight',em=(5,))+
       '<p class="footnote">本次所有受扰后完成的回合都满足扰动前持稳条件，因此本表有扰动行的完成率等于恢复率。其他失败共 4 次，均为 C 组终点平面误差略超 3 mm。未提起不计为掉落。</p>'+
       '<h3>配对差值与 95% 区间</h3>'+
       table(['对比','配对数','差值','物体重采样区间','仅前者','仅后者'],contrasts,'tight',em=(0,1))+
       '<p class="footnote">单位为百分点。仅前者和仅后者指该行事件只发生在其中一组，掉落越少越好，恢复越多越好。前两行是主问题，其余为分层解释。</p>'+
       '<div class="grid2 equal"><div class="panel"><h4>RQ1　未观察到掉落率下降</h4><p>A、B 总掉落率分别为 23.61% 和 23.78%。B 在无扰动下多掉 17 次，受扰时少掉 14 次。B 的未提起次数也更多，不能只看受扰掉落数。</p></div><div class="panel"><h4>RQ2　配对优势仍然存在</h4><p>只看三组在扰动前都夹稳的 835 对，A、B、C 分别恢复 450、446、772 次。C 为 92.46%，B 为 53.41%。主结果仍保留所有 900 对。</p></div></div>'+
       note('<b>改变分母的影响</b>　如果只在成功提起的回合中计算总掉落率，A 为 425/1,750（24.29%），B 为 428/1,714（24.97%），C 为 87/1,712（5.08%）。仅加触觉后仍没有下降。')+
       '<p class="footnote">按 36 个物体组合做 20,000 次成组配对重采样，每次保留整个组合内的起点和训练种子。5 个百分点是本研究事先选用的实用参考。这里没有做正式等效性检验。</p>',
       '主分析　results/rates.csv · differences.csv · overall.csv · conditional.csv')
def heatmap():
    board=''
    t=main[main.pulse_N>0]
    for a in 'ABC':
        m=t[t.arm==a].groupby(['mass_g','mu']).recovered.mean().unstack()
        grid='<div class="heat"><span>g</span>'+''.join(f'<span>{x:.2f}</span>' for x in m.columns)
        for k,row in m.iterrows():
            grid+=f'<span>{k}</span>'
            for v in row:
                bg=','.join(str(round(x+(y-x)*v)) for x,y in zip((233,243,240),(0,106,91)))
                grid+=f'<div style="background:rgb({bg});color:{"white" if v>.56 else "#193940"}">{v*100:.0f}</div>'
        board+=f'<div><h4>{badge(a)} {"视觉" if a=="A" else "视觉与触觉" if a=="B" else "加入恢复示范"}</h4>{grid}</div></div>'
    return '<div class="grid3">'+board+'</div>'
def transfer():
    t=main[main.pulse_N>0]
    rows=[]
    for mu,x in t.groupby('mu'):
        a,b,c=[x[x.arm==s] for s in 'ABC']
        rows.append([f'{mu:.2f}',*(int(u.recovered.sum()) for u in (a,b,c)),pct(c.recovered.sum(),150),
                     int((~c.lifted).sum()),int(c['drop'].sum()),int((c.lifted&~c['drop']&~c.success).sum())])
    pg('05 &nbsp; / &nbsp; 未见接触条件','恢复失败集中在两种低摩擦条件',
       '对于 μ ≥ 0.46 的 24 种物体组合，C 组在 600 次扰动测试中全部完成。余下 12 种低摩擦组合只有 178/300 次成功，且质量与成功率并非严格单调。',
       fig(heatmap(),'图 5　行是质量（g），列是摩擦系数 μ。每格 25 次受扰测试，数字为恢复率（%），颜色越深表示恢复率越高。0 和 100 只描述这 25 次试验。')+
       '<h3>按摩擦系数拆分，单组每行 150 次</h3>'+
       table(['μ','A 恢复','B 恢复','C 恢复','C 恢复率','C 未提起','C 掉落','C 其他'],rows,'tight',em=(0,1))+
       '<h3>同为 79 g，两种摩擦条件下的反应</h3>'+
       '<div class="grid2"><div class="panel"><h4>μ = 0.38　C 成功 25 / 25</h4><p>A、B 均为 0/25。视频的第二段选自该组合，C 在外力开始后 80 ms 达到收紧阈值，最终误差 0.81 mm。</p></div><div class="panel"><h4>μ = 0.32　C 成功 0 / 25</h4><p>视频第三段沿用相同训练种子与起点编号。C 同样在 80 ms 达到阈值，但在 1.056 s 判为掉落。两个组合的初始微小偏移由各自种子生成。</p></div></div>'+
       note('<b>失败发生在哪个阶段</b>　C 组 122 次受扰失败中，44 次没有提起，12 次在外力开始前已掉落，63 次在夹稳后掉落，3 次放置超差。仅加快扰动后的反应，无法修复全部失败。')+
       '<p class="footnote">这里的“物体”指固定外形下的质量与摩擦配对。颜色、几何、顺应性、目标位置和照明未随机化，不能外推到任意新物体。</p>',
       '物体分层　results/by_object.csv · friction.csv · failure_types.csv · media/examples.json')
def mechanism_plot():
    ids=('test_19_00_0','test_19_00_1','test_18_00_1')
    cols=('#69818c',C,'#b94729')
    data=[get_sig('C',uid) for uid in ids]
    x=lambda t:54+598*(t-.8)/.5
    v=''
    for j,(label,lo,hi,ticks) in enumerate([('双指变暗量 / 10³ 灰度级',0,4.5,[0,2,4]),('目标开度 / mm',24,29,[24,26,28]),('物体高度变化 / mm',-5,45,[0,20,40])]):
        off=j*108
        y=lambda z:off+98-72*(z-lo)/(hi-lo)
        v+=text(8,off+14,label,'start','font-weight:600;fill:#193745;font-size:12.4px')
        v+=rect(x(.94),off+25,x(1.14)-x(.94),74,'#f8e9d7')
        for z in ticks:v+=line(54,y(z),652,y(z))+text(45,y(z)+4,z,'end')
        for i,(d,c) in enumerate(zip(data,cols)):
            z=[(d[:,5]+d[:,6])/1000,d[:,2],d[:,0]][j]
            v+=path([(x(n/50),y(z[n])) for n in range(40,66)],c,2.15,'4 3' if i!=1 else '')
    for t in [.80,.86,.94,1.,1.06,1.14,1.22,1.3]:
        v+=text(x(t),337,f'{t:.2f}')
    v+=text(650,354,'时间 / s','end')
    return key(list(zip(cols,['μ 0.38 · 无扰动','μ 0.38 · 受扰后恢复','μ 0.32 · 受扰后掉落']))+[('#f3d7b1','扰动时段')])+svg(676,358,v)
def mechanism():
    pg('06 &nbsp; / &nbsp; 时序证据','收紧夹爪有时仍来不及阻止掉落',
       'C 组在 900 次扰动中有 627 次明显收紧，反应时间中位数 100 ms，四分位范围 100–120 ms。A、B 在相同判据下均为 0 次。C 在无扰动对照窗口仅 4 次达到阈值。',
       fig(mechanism_plot(),'图 6　视频三段中的 C 组轨迹。每 20 ms 取样一次。变暗量为相对空载参考的正灰度差之和，未换算为压力。指令标在决策时点，响应时间记在该段 20 ms 指令执行结束时。')+
       '<h3>对照收紧动作与最终结局</h3>'+
       table(['扰动后 300 ms 内','计划回合','恢复成功','掉落','未提起','放置超差'],[
          ['收紧超过 0.6 mm','627','564','63','0','0'],
          ['未达到阈值','273','214','12','44','3']],'tight')+
       '<p class="footnote">以外力前 100 ms 的平均目标开度为参照，查看其后 300 ms 内的最大缩减。未达阈值组包含扰动前已经失败的回合。收紧与否取决于物体和状态，不能把两行成功率直接当作收紧的因果效应。</p>'+
       note('<b>从图像看失稳过程</b>　在 564 次收紧且恢复的回合中，双指变暗量中位数在 0.92、1.04、1.14 s 依次为 4,606、635、11,266。收紧仍掉落的 63 次则为 3,752、0、0。这是按结局回看的描述，尚不能证明能提前检测所有滑移。'),
       '时序分析　results/response.csv · tightening.csv · contrast_C.csv · signals.npz')
def bar_figure():
    v=''
    for i,(title,nums) in enumerate([('实时闭环',[778,75,44,3]),('重放正常指令',[461,394,44,1]),('持续冻结触觉',[63,391,44,402])]):
        y=6+40*i
        v+=text(96,y+18,title,'end','font-weight:600;font-size:12px')
        x=106
        for k,(n,c) in enumerate(zip(nums,[C,'#ba593b','#afc4c9','#65788e'])):
            w=n*560/900
            v+=rect(x,y,w,29,c)
            if n>=40:v+=text(x+w*.5,y+19,n,'middle',f'fill:{"#112f3e" if k==2 else "white"};font-weight:550;font-size:12px')
            x+=w
    return key([(C,'恢复'),('#ba593b','掉落'),('#afc4c9','未提起'),('#65788e','其他未完成')])+svg(676,122,v)
def counter():
    pg('07 &nbsp; / &nbsp; 预设诊断','正常动作重放能解释多少次成功',
       '将同一 C 模型无扰动时实际发出的整条动作序列，原样施加到相同起点的扰动环境。另一路诊断从扰动开始把两指图像固定为 0.92 s 的最后一帧，腕部图像和本体状态仍实时更新。',
       fig(bar_figure(),'图 7　每行 900 次同条件测试。持续冻结会一直影响到放置和松开。图中极窄的灰色段为实时闭环 3 次、指令重放 1 次其他未完成。')+
       table(['条件','恢复次数','恢复率','总掉落率','已提起、未掉落但未完成'],[
          ['实时 C','778 / 900','86.44%','8.33%','3'],
          ['正常指令开环重放','461 / 900','51.22%','43.78%','1'],
          ['持续冻结双指图像','63 / 900','7.00%','43.44%','402']],'tight',em=(0,))+
       '<h3>实时控制相对正常指令重放</h3>'+
       '<p>两者均成功 459 次，只有实时闭环成功 319 次，只有重放成功 2 次，两者均失败 120 次。净恢复率差为 <strong>+35.22 个百分点</strong>，95% 物体配对区间为 +20.56 至 +50.78。319 个仅闭环成功的回合都出现了明显收紧。</p>'+
       table(['按实时回合分组','两者均恢复','仅实时恢复','仅重放恢复','两者均失败'],[
           ['明显收紧','245','319','0','63'],['未明显收紧','214','0','2','57']],'tight')+
       '<p>因此，仅靠 C 在扰动前形成的夹持方式不能解释全部成功。闭环相对开环的差别同时含视觉、本体状态、触觉与后续动作的反馈，不能从这组差值单独估算触觉贡献。</p>'+
       '<h3>为什么持续冻结会低估防滑能力</h3>'+
       '<p>持续冻结下，物体掉落从 75 次增至 391 次。同时，另外 402 次虽已提起且未判掉落，结束时两指仍接触物体。持续显示接触图像可能阻碍松手。7.00% 的恢复率混合了运输失稳与释放失败。</p>'+
       note('<b>如何拆分</b>　保持主结果不变，另做只影响接触失稳早期的短时输入替换。第 10 页把它单独列为探索性试验。窗口结束后恢复实时传感，让策略仍可正常执行下放与释放。',True),
       '预设诊断　results/open.csv · freeze.csv · control_cross.csv · diagnostics.csv')
def robustness():
    st=[]
    for con,label in [('mild','较弱'),('main','基准'),('hard','较强'),('early','提前'),('late','推迟')]:
        x=stress.loc[(con,'C')]
        d=diag.loc['C_minus_B_'+con]
        st.append([label,f'{x.peak_N:.2f}',f'{x.onset_s:.2f}',*[f"{stress.loc[(con,a)].recovery_pct:.1f}%" for a in 'ABC'],sign(d.diff_pp,1),ci(d,1)])
    by=read('overall_by_seed').set_index(['train_seed','arm'])
    runs=[]
    for i in seeds:
        x=[by.loc[(i,a)] for a in 'ABC']
        runs.append([i,*[int(v['drop']) for v in x],*[int(v.recovered) for v in x],sign((x[2].recovered-x[1].recovered)/1.8,1)])
    pg('08 &nbsp; / &nbsp; 稳健性','外力更强时，三组的恢复率都下降',
       '四个额外条件各运行 540 次，每组取 36 个物体的首个起点和 5 个种子。为了公平比较，表中的基准也只用主测试的相同起点，因此基准值与全样本略有不同。',
       '<h3>每种条件每组 180 回合</h3>'+
       table(['条件','峰值 N','起始 s','A 恢复','B 恢复','C 恢复','C − B','95% 区间'],st,'small',em=(1,))+
       '<p class="footnote">最后两列单位为百分点。调整强度时起始时间不变，调整时间时峰值不变。持续时间均为 200 ms。新条件仅作诊断，没有用于调参。</p>'+
       '<h3>主测试的五个训练种子</h3>'+
       table(['种子','A 掉落','B 掉落','C 掉落','A 恢复','B 恢复','C 恢复','恢复差 C − B'],runs,'small')+
       '<p class="footnote">每个种子每组共 360 回合，其中 180 回合有扰动。前六列结果为次数，最后一列为百分点。五个种子的 C − B 恢复率差均为正。B − A 的总掉落差随种子改变方向。</p>'+
       '<h3>将训练随机性和物理参数一起纳入重采样</h3>'+
       table(['95% 配对区间，百分点','按物体组合','组合与种子','质量、摩擦与种子'],[
          [k,ci(r),ci(r,2,'_seed'),ci(r,2,'_grid')] for k,r in [('B − A 总掉落',est.loc['RQ1']),('C − B 扰动恢复',est.loc['RQ2'])]],'tight')+
       '<p>按质量和摩擦分别重采样，保留整行、整列的相关性，区间明显变宽。C − B 的恢复优势仍为正。每个物理因子只有 6 个测试水平，区间描述的是这个设计下的敏感性。</p>'+
       note('<b>判据敏感性</b>　若只采用空中失去支撑的定义，B 组总掉落数从 428 减至 427，A 与 C 不变。扰动条件下 C − B 的掉落差从 −37.33 变为 −37.22 个百分点。'),
       '敏感性分析　results/stress.csv · diagnostics.csv · overall_by_seed.csv · differences.csv')
def limits():
    pg('10 &nbsp; / &nbsp; 研究边界','结论适用于哪些问题',
       '这次实现覆盖课程提案中的刚体抓取与放置、两项策略对照和未见接触条件测试。提案还涉及实物手持采集、软物体包装与损伤检查，目前没有这些实验的证据。',
       '<h3>两个问题的回答</h3>'+
       '<div class="grid2"><div class="panel"><h4>RQ1　触觉输入会减少掉落吗？</h4><p>在只有正常示范的设置中，A、B 的总掉落率接近。没有证据表明仅增加双指图像会降低这一任务的掉落风险。结果不能推广为所有触觉传感器都无效。</p></div><div class="panel"><h4>RQ2　恢复示范能改善恢复吗？</h4><p>固定总示范数与训练步数后，C 相对 B 提高了 36.89 个百分点。这一差异支持在当前视触觉策略中加入受扰和纠偏的联合示范。</p></div></div>'+
       '<h3>哪些因素尚未分离</h3>'+
       stack([('动作与经历','C 同时接触到扰动状态和教师的纠偏动作。实验不能分别估计这两部分各自的贡献。没有训练仅用视觉加恢复示范的第四组，因此无法检验触觉与示范的完整交互。'),
              ('触觉与状态','三组都读取腕部位置和实际开度。夹爪开度本身可能反映负载。输入替换衡量已训练策略的敏感性，替换后多路观测也可能彼此不一致。'),
              ('场景覆盖','研究只改变同一刚体外形的质量与摩擦。单一搬运方向、狭小起点偏移、固定光照、近似同步且无真实硬件延迟，使策略可能利用高度和位置判断动作阶段。'),
              ('安全与迁移','合成灰度无法提供经过标定的接触力或材料损伤。模拟的收紧动作不可直接用作实机安全指令。没有对脆弱物体施力或其损坏程度作出判断。')])+
       '<h3>下一轮最值得验证的改动</h3>'+
       '<p>优先在新的留出参数上增加“仅视觉 + 恢复示范”对照，保持总示范数不变。为低摩擦物体补充提起前调整和重新夹持示范。另用横向扰动、延迟与灰度噪声测试稳定性，再考虑有独立变形观测的软物体任务。</p>'+
       '<h3>哪些材料可以直接复用</h3><p>三组最终权重可直接在 L10 场景执行闭环推理。无损三路图像适合进一步研究触觉表征，物体轨迹和接触掩码可用于重新标记掉落。若用测试集开发新方法，需要另留新对象作独立评估。</p>'+
       note('<b>建议采用的表述</b>　同样使用腕部 RGB 和双指灰度的策略，在加入配对的收紧示范后，减少了本组仿真条件下的受扰掉落。仅添加触觉输入未显示同样收益。'),
       '研究问题　Handheld UMI and 9DTact — Course Research Proposal · 本实验 protocol.md')
def reproducibility():
    cpu=json.load(open(R/'cpu_check.json'))
    worst=max(v['max_abs_mm'] for v in cpu)
    worst_pose=max(v['replay_error_mm'] for v in json.load(open('media/examples.json')))
    pg('附录 &nbsp; / &nbsp; 评分与复现','从传感器帧追溯到结果表',
       '实验在单张 NVIDIA RTX 4090 上运行。云端训练和仿真使用 Python 3.12.3、PyTorch 2.7.0a0（NVIDIA 25.03 镜像）、CUDA 12.8、MuJoCo 4.1.0 和 NumPy 1.26.4。',
       '<h3>独立判分使用 250 Hz 物理轨迹</h3>'+
       stack([('提起和掉落','方块中心比初始静止高度高至少 10 mm 即为提起。之后若高度超过 5 mm 且连续 4 个采样点双指均无接触，或高度低于 1 mm 且距目标超过 4 mm，则计掉落。'),
              ('完成放置','最大升高超过 30 mm，末端平面误差小于 3 mm，高度误差绝对值小于 1 mm，结尾两指均已松开，过程中无掉落且无意外物体接触。'),
              ('恢复成功','在预定扰动前一刻高度超过 25 mm、两指均接触且未发生掉落，随后完成放置。以所有预定受扰回合为分母。成功抵御扰动可以不出现明显的主动收紧。')])+
       '<h3>实验材料与证据</h3>'+
       table(['内容','项目内路径','用途'],[
       ['冻结计划','<code>protocol.md · plan/protocol.json</code>','核对 5,400 项排程和输入摘要'],
       ['训练记录','<code>data/demos.h5 · data/manifest.json</code>','140 条配对示范与组别映射'],
       ['最终策略','<code>weights/{A,B,C}*/step4000.pt</code>','15 份 EMA 权重和各自训练曲线'],
       ['逐回合结果','<code>results/*.csv · *_telemetry.tar</code>','重算所有条件的得分与区间'],
       ['主测试图像','<code>frames/frames_00.h5 … 14.h5</code>','702,000 个三路同步观测时点'],
       ['对照回放','<code>media/explorer.html · comparison.mp4</code>','筛查所有主回合并复看三组案例']],'tight left')+
       '<h3>可重复性检查</h3>'+
       f'<p>40 对训练示范中，扰动前触觉、状态和动作完全匹配。腕部 RGB 的 71,442,432 个通道值中仅 1 个相差 1 个灰度级。三路主测试图像均按解码后内容校验。用本机 CPU 从保存的传感器输入重算全部模型的 45 条轨迹，最大动作差为 {worst:.6f} mm。视频 9 段外部复演与保存的六个位置及开度量最大差小于 10⁻⁸ mm。</p>'+
       '<p>另在独立目录用本机 CPU 和重新渲染的图像闭环复跑视频中的 9 个测试，提起、掉落、完成和恢复判定全都一致，终点平面误差最多相差 0.96 mm。不同平台不能保证逐帧完全相同。</p>'+
       '<p class="footnote">测试列表在运行前于本地固定，未经外部注册。主统计和诊断均从已保存轨迹重算。完整命令、字段与归档校验步骤见研究目录的 README.md。图像分卷另存，三段视频所用图像也已随核心包提供。</p>',
       '核验　audit.py · qa_rollouts.py · qa_window.py · check_inference.py · logs/runtime.json')
def windows():
    d=read('window_summary').set_index('mode')
    names=['实时重复','冻结双指','R　腕部','T　双指','P　本体','R + T','R + P','T + P','R + T + P']
    records=[]
    for i,(k,x) in enumerate(d.iterrows()):
        records.append([names[i],int(x.tight_n),int(x.drop_n),int(x.x_n),f'{x.x_pct:.2f}%',
                        '基准' if i==0 else sign(x.diff_pp), '—' if i==0 else ci(x,1)])
    pg('09 &nbsp; / &nbsp; 追加的探索性试验','只替换 300 毫秒的双指图像',
       '看到持续冻结影响松手后，追加 8,100 次短窗口测试。使用原来 5 个 C 模型，完全不再训练。所有回合仍施加标准外力，只有策略接收到的部分观测发生变化。',
       '<h3>窗口从 0.94 s 开始，共 15 帧</h3>'+
       '<p>除短时冻结外，把指定通道换成该模型、物体、起点和噪声种子对应的无扰动回合在同一时刻的记录。R 表示腕部 RGB，T 表示两指灰度，P 表示实测腕部 x、z 和开度。1.24 s 起所有新帧恢复实时输入，既有四帧历史自然移出。</p>'+
       table(['替换通道','收紧','掉落','恢复','恢复率','变化','95% 区间'],records,'tight',em=(0,3))+
       '<p class="footnote">每行 900 次。变化为相对实时重复的恢复率差，单位为百分点。冻结双指一行用 0.92 s 的图像保持 300 ms。区间按物体重采样，未做多重比较校正。</p>'+
       '<div class="grid2 equal"><div class="panel"><h4>双指变化与主动收紧有关</h4><p>仅替换双指图像，明显收紧从 627 次降至 5 次，恢复少了 318 次，掉落恰好多了 318 次。仅替换腕部图像时，恢复率变化为 +0.22 个百分点。</p></div><div class="panel"><h4>防滑和松手可以分开检查</h4><p>短时、持续冻结均有 391 次掉落。短时冻结恢复 463 次，持续冻结只有 63 次。短时冻结没有出现已提起、未掉落却在结束时仍接触物体的回合。</p></div></div>'+
       note('<b>证据边界</b>　结果支持已训练的 C 在这一时段利用双指图像调整夹持。替换输入会让感知与物理状态不完全一致，也没有重新训练单视觉恢复模型。无法据此证明视觉永远不能学会恢复。')+
       '<p class="footnote">不替换的重复组与原 C 的 900 个回合结局全部一致。重复运行的最大目标差为 0.085 mm。九类试验扰动前最大目标差为 0.030 mm 以内，每类均有 844 次已持稳。</p>',
       '探索性分析　window_protocol.md · window.py · results/window.csv · window_summary.csv')
def build():
    pages.clear()
    # Narrative and selected examples refer to the archived study only.
    assert len(main)==5400 and overall['drop'].tolist()==[425,428,87]
    assert overall['recovered'].tolist()==[450,446,778]
    assert read('window_summary').x_n.tolist()==[778,463,780,460,775,462,774,461,461]
    for f in (hero,physics,observation,policy,primary,transfer,mechanism,counter,robustness,windows,limits,reproducibility):f()
    doc='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>双指触觉与抓取恢复 · UMI 仿真研究</title><style>'+Path('report.css').read_text()+'</style>'+''.join(pages).replace('@N@',str(len(pages)))+'</html>'
    (OUT/'GraspRecovery.html').write_text(doc)
    print('Report',len(pages),'pages')
if __name__=='__main__':build()
