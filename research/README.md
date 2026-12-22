# 双指触觉与抓取恢复 · UMI L10

这是课程提案中刚体抓取、搬运、放置任务的仿真实现。用 MuJoCo 4.1.0 执行接触动力学，PyTorch 训练图像条件的 Diffusion Policy。当前目录的所有命令均从 `UMI_VT01/research` 运行。

- [研究报告 PDF](output/pdf/GraspRecovery.pdf) 和 [可在浏览器中阅读的报告](output/pdf/GraspRecovery.html) 含设计、判据、两项主比较、负面结果、失效案例、短窗口诊断和证据边界。
- [三组闭环策略](media/comparison.mp4) 长 34.2 秒，依次为正常搬运、扰动中成功纠偏、低摩擦下纠偏失败。[配对教师示范](media/demonstrations.mp4) 长 22.8 秒，选取训练恢复回合中滑移量排序的第 20 和第 40 个。两段均为四分之一速，时钟显示仿真时间。
- [离线浏览器](media/explorer.html) 可选全部 36 种测试条件、训练种子、起点和扰动，内置三段对照案例的 9 条完整传感器记录与全部 5,400 回合的曲线。完整包在本机运行 `./env.sh explore.py --serve` 后，打开终端显示的地址，即可调阅任一主测试的图像。服务器仅监听本机，按 Ctrl+C 退出。
- [结果表](results/rates.csv) 按条件拆分，[主比较与区间](results/differences.csv) 和 [逐回合记录](results/main.csv) 可直接用电子表格打开。

## 实测结论

组别 | 训练集 | 总掉落 | 无扰动完成 | 有扰动掉落 | 扰动恢复
---|---|---:|---:|---:|---:
A · Vision | 100 正常 | 425/1,800 (23.61%) | 875/900 | 425/900 | 450/900 (50.00%)
B · Vision + Touch | 与 A 同一批 100 正常 | 428/1,800 (23.78%) | 840/900 | 411/900 | 446/900 (49.56%)
C · Vision + Touch + Recovery | 60 正常 + 40 配对恢复 | 87/1,800 (4.83%) | 843/900 | 75/900 | 778/900 (86.44%)

- **RQ1**　B − A 总掉落率为 +0.17 个百分点，95% 物体配对区间为 [−0.33, +0.67]。未观察到仅添加触觉会减少掉落。未提起单列，A/B/C 分别有 50/86/88 次。仅对已提起试验计掉落时结论方向相同。
- **RQ2**　C − B 扰动恢复率为 +36.89 个百分点，95% 区间为 [+22.44, +52.11]。所有 900 个扰动起点都保留。只看三组扰动前都夹稳的 835 对，B 恢复 446 次，C 恢复 772 次。
- **防滑动作**　C 受扰时 627 次明显收紧，其中 564 次完成，另有 214 次未明显收紧也完成。只在 300 ms 窗口换入同模型无扰动回合的双指图像后，明显收紧降到 5 次，恢复 460/900。替换腕部图时恢复 780/900。该项是主测试后追加的敏感性检查。
- **适用范围**　实验对象为同一几何、不同质量和指垫接触摩擦的刚性方块。使用合成灰度、脚本教师和低自由度控制，未开展真人手持采集、实物可靠性、压力标定、二次捡拾、柔性包装或无损伤评估。C 同时改变了扰动经历与纠偏示范。未训练“仅视觉 + 恢复”组，不能从本结果推断触觉不可替代。

## 快速运行

在已有的本机研究目录和原云实例上，`env.sh` 会选择已部署的解释器。压缩包不捆绑虚拟环境。使用 Python 3.12，可先安装与机器匹配的 PyTorch 2.7，再安装 [Python 依赖](requirements.txt)。Ubuntu 需可用的 EGL/OpenGL 与 GPU 驱动，训练主要使用 CUDA，动力学与触觉合成使用 CPU。无 GPU 时可在安装了 OSMesa 的 Linux 上设置 `MUJOCO_GL=osmesa`，Mac 使用本机图形上下文。仅核查结果表或权重不需创建渲染窗口。

```bash
# 仅用于新建环境，已部署目录可从 verify_release.py 开始
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 读取随包权重、训练数据与测试表，核对哈希、配对区间和视频
./env.sh verify_release.py

# 9 个独立闭环回合，将原始图像、目标和得分写入一个新目录
./env.sh sample_trial.py --seed 17 --out sample_run

# 指定一个起点，在 CPU 上分别运行 A、B、C
./env.sh sample_trial.py --seed 83 --uids test_19_03_1 --device cpu --out sample_83
```

`sample_trial.py` 从仿真初态开始重新渲染、推理和积分，无须读取录制的动作或示范。结果为 `summary.csv` 和各策略独立的 HDF5 / NPZ。输出目录必须尚不存在。不同平台的像素、浮点运算和闭环轨迹可能不同。已在独立的 Mac 目录验证三种条件共九回合，判定与云端一致，见 [复跑结果](results/local_check.csv)。另从保存的同一批输入在 CPU 重算 15 个模型的 45 条轨迹，见 [逐轨迹差异](results/cpu_check.json)。

`env.sh` 支持用 `UMI_PYTHON` 指定解释器绝对路径。RTX 4090 的原始运行环境见 [云端环境](logs/runtime.json)、[依赖版本](logs/library_versions.txt) 和 [本机复核环境](logs/local_versions.json)。已预装 NVIDIA PyTorch 2.7.0a0 的镜像可保留原厂包，另外安装 requirements.txt 中除 torch 以外的依赖。

## 实验分配和判据

1. [物体与起点](design.py) 以质量、摩擦系数笛卡尔积构造训练 25、验证 9、测试 36 种组合。三套质量水平互斥，三套摩擦水平也互斥。测试物体外形相同，每个组合 5 个起点，起点位置和初始开度轻微随机。ID `test_19_03_1` 表示测试组合 19、起点编号 03、有扰动。组合从 0 开始，质量为外层、摩擦为内层。
2. [教师](expert.py) 以相对下滑超过 0.36 mm 为信号，40 ms 内将无载目标开度缩至 25 mm。100 条正常与 40 条恢复组成 140 个唯一回合，C 仅在 40 个指定槽位替换正常示范。每组恰好训练 100 条。40 对起点、速度和外力前动作相同。每回合 130 个来自同一时钟的控制时点。查看 [训练分配](data/manifest.json) 和 [预实验](data/pilot.json)。
3. [策略](policy.py) 与 [训练循环](train.py) 使用 4 帧历史，腕部 RGB 池化到 64 × 48，双指灰度以空载图减去当前帧，对齐后各裁出 48 × 48。三组均读实测 x、z、开度及其时序变化，A 的触觉残差清零。3 轴目标为相对 x/z 和绝对开度。无力、物体真值、外力标志或全局时钟输入。64 级余弦扩散，直接拟合干净动作，预测 8 个时点，8 步 DDIM、4 次采样取平均，只执行首个目标。相同运动限幅和 EMA，训练种子 17、41、83、109、137，每个 4,000 步、批量 128。训练日志见 [合并损失](results/training.csv)。
4. [物理环境](world.py) 改变方块质量并成比例调整惯量，指垫和物体均设置相同滑动摩擦系数，在接触中复核有效值。施加 0.94–1.14 s 的世界 −z 质心力，峰值 1.05 N，正弦平方包络，冲量 0.105 N·s。无扰动与受扰使用同一起点、相同噪声序列。物理积分 1 ms，目标插值和记录 4 ms，每 20 ms 观察、规划。
5. [独立复算器](qa_rollouts.py) 逐时点判定提起和掉落。升高至少 10 mm 后，若高于 5 mm 且连续四个物理采样点双指均不接触，或提前降至低于 1 mm 且距目标超过 4 mm，判为掉落。完成需最大升高超过 30 mm、最终平面误差小于 3 mm、绝对高度误差小于 1 mm、已松手、无异常物体接触且无掉落。恢复另要求外力前已升高超过 25 mm、双指接触且未掉落。统计基于所有预定扰动回合。响应以外力前 100 ms 平均开度命令为基线，后 300 ms 的收紧超过 0.6 mm 才计为明显响应。
6. [冻结方案](protocol.md) 与 [实际排程和文件摘要](plan/protocol.json) 于主测前保存在研究目录，未做第三方预注册。先按同一物体、起点、训练种子和扰动状态配对，再对 36 个物体整组重采样 20,000 次，给出 2.5% 和 97.5% 分位数。另独立重采样物体和种子，或分别重采样质量、摩擦和种子。详见 [统计实现](analysis.py)。若某一格全为 0 或 100%，仅表示该格观测值。

## 归档与字段

`results/` 包含的逐回合表共 18,000 行，**只有 5,400 行属于主测试**。其余是验证或共用同一批起点的诊断，不能当作额外独立物体。200 次教师预实验另见 `data/pilot.json`，不计入这些记录。

文件 | 条数 | 试验条件
---|---:|---
`val.csv` | 540 | 9 个验证组合，每种 2 个起点，三组、五个种子和两种外力条件
`main.csv` | 5,400 | 三组主实验，无扰动与受扰各半
`freeze.csv` | 900 | 仅 C，从 0.94 s 开始保持 0.92 s 的双指图像直至结束
`open.csv` | 900 | 仅 C，将其无扰动动作开环施加于相同受扰场景
`early.csv`、`late.csv` | 1,080 | 外力提前至 0.78 s 或推迟至 1.18 s，每个条件每组 180 次
`mild.csv`、`hard.csv` | 1,080 | 峰值改为 0.75 N 或 1.35 N，每个条件每组 180 次
`window.csv` | 8,100 | 仅 C，事后探索，含 900 次实时重复和 8 种短时干预，见 [设计](window_protocol.md)

`window.csv` 的 `diagnostic` 列中，live 为无干预重复，hold 为短时冻结，其余字母指定取自对应正常回合的观测。R 是腕部，T 是两指，P 是实测 x/z/开度。干预只在 0.94–1.22 s 的 15 个观测时刻生效，1.24 s 起新帧恢复实时，历史自然移出。[各条件计数](results/window_summary.csv) 和 [失败类型](results/failure_types.csv) 可以区分持续冻结导致的释放失败与掉落。

- `weights/{A,B,C}{seed}/step4000.pt` 保存 EMA 参数、训练步数、批量、组别、种子和示范清单摘要。无优化器状态。每份权重均对应同目录下的 `loss.jsonl`。用 `policy.load(path, device)` 加载，闭环接口见 `rollout.Agent`。
- `data/demos.h5` 用示范 UID 作组名。`rgb` 形状为 [130,96,128,3]，`mono` 为 [130,2,96,96]，uint8，左右顺序。另存 `gray_reference`、`time_s`、`label_time_s`、动作与评估真值。A 也保存触觉供对照，模型看不到动态触觉信息。
- 完整包的 `results/*_telemetry.tar` 保存每个回合的压缩 NPZ。运行 `./env.sh restore.py` 后，原始记录位于 `trials/{条件}/{组别与种子}/{uid}.npz`。验证在 `val/main`，短窗口实验在 `trials/window/{diagnostic}`。恢复前验证 SHA-256，遇到内容不同的已有文件会停止。
- NPZ 的 `state` 为 [130,3] 实测 x、z、开度，`plan` 为 [130,8,3] 解码后的未来目标，`action` 为 [130,3] 实际采用的限幅目标，均为 mm。`truth` 为 [650,8]，依次是腕部 x、z、实测开度、物体 x、物体 y 加 3 mm、物体中心 z 减 12 mm、指垫接触掩码、向上为正的外力 Fz（N）。接触掩码 0/1/2/3 分别表示无、左、右、双指。观测索引 i 在 i × 20 ms，真值索引 j 在 (j+1) × 4 ms。`meta` 为 JSON。开环只保存命令、物理记录与元数据。
- `frames/frames_00.h5` 到 `frames_14.h5` 每份 360 主测试回合，`validation.h5` 含 540 个验证回合。原始图像按 uint8 时间差分无损保存，直接读取数据集得到的是差分序列。下方示例会还原每帧并校验。诊断组保留全部轨迹与标记，没有另存逐帧图像。轻量包的 `media/recordings.h5` 含视频使用的 9 个主测试回合。
- `results/signals.npz` 是 5,400 回合 × 130 时点 × 9 个显示通道，行号为 `main.csv` 中的 `order`，各字段名称见 `fields`。灰度变暗量为各指相对空载的正灰度差之和，只用作描述。浏览器为显示做了量化，独立判分始终读浮点原轨迹。

```python
# 在研究目录运行
from frames import load_frames
rgb, gray = load_frames("C", 17, "test_19_00_1")
print(rgb.shape, gray.shape)
left_at_one_second = gray[50, 0]
```

## 从结果复算到完整重跑

轻量包与完整包均可用下列命令复算摘要。要另存探索数据，可先复制研究目录，避免覆盖原有统计表。

```bash
./env.sh analysis.py
./env.sh analysis_window.py
./env.sh supplement.py
```

以下原始记录复核用于完整包。重算的 CSV 写入新的复核目录。

```bash
./env.sh restore.py
./env.sh qa_rollouts.py val main freeze open early late mild hard --out review
./env.sh qa_window.py --out review
./env.sh frames.py verify
./env.sh validation_images.py
./env.sh check_inference.py trials/main test_19_00_0 test_19_00_1 test_18_00_1 --out review/recomputed.json
```

**独立重跑** 使用 Ubuntu 24.04、Python 3.12、可用的 CUDA 和 EGL。请指定一个尚不存在的绝对路径。脚本会复制仿真所需材料到新目录，不修改本次存档。需要 GNU tar、sha256sum 和足够的存储空间，建议预留 15 GB 以上。可设置 `WORKERS=2` 降低并发，实际运行用了 6 个评估进程。以下四种模式择一执行。

```bash
# 只准备独立目录并验证示范和权重
./reproduce.sh prepare "$PWD/repeats/prepared"
# 保持随包 15 份权重，从重新仿真开始
./reproduce.sh weights "$PWD/repeats/evaluation"
# 保持随包示范，重新训练 15 个模型
./reproduce.sh demos "$PWD/repeats/retrained"
# 从预实验、采集、训练、冻结新计划到闭环评估
./reproduce.sh fresh "$PWD/repeats/from_scratch"
```

重跑时 `expert.py`、`collect.py`、`train.py`、`run_evaluation.sh`、`counterfactual.py` 和 `run_window.sh` 各有独立入口。初次训练的 17 号种子顺序为 C、A、B，之后种子按 A、B、C 训练，每次重设随机种子。重跑不会把当前报告的文字套到新数据上。不同渲染器、操作系统、CUDA 或浮点实现可能改变临界接触和训练结果。

**重建展示材料** 需要完整包和恢复后的 NPZ。运行 `./env.sh signals.py`、`./env.sh excerpts.py`、`./env.sh replay_video.py`、`./env.sh demonstration_video.py` 和 `./env.sh explore.py`。视频所示外部视角由原始动作复演，只在复演和保存记录的最大误差低于 0.01 mm 时导出。三路传感器图取自真实存档。Linux 机器如需视频中文字，安装 Noto CJK 字体。报告正文针对已交付实验编写，`./env.sh report.py` 生成含图的 HTML，`node print_report.cjs` 通过 Playwright 和 Chrome 导出 A4 PDF。网页交互检查使用 `mkdir -p scratch` 和 `node check_explorer.cjs`。Node 工具仅重排已有内容和做展示测试，安装 Playwright 并令 Node 可解析此包即可。

[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) 和 [DDIM](https://arxiv.org/abs/2010.02502) 提供方法依据。[MuJoCo tactile](https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#sensor-tactile) 提供几何深度，[GelTip](https://danfergo.github.io/geltip-sim/) 与 [9DTact](https://linchangyi1.github.io/9DTact/) 提供曲面及明暗成像参考。当前模型没有复现 [SimTac](https://arxiv.org/abs/2511.11456) 的完整粒子和光学仿真。原 UMI 资源与许可随包保留，见 [sim/LICENSE](../sim/LICENSE)。
