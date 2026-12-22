# UMI 抓取恢复实验 · 队友接手

代码基于 MuJoCo 4.1.0、Python 3.12、PyTorch 2.7。主实验共 5,400 回合。Vision、Vision + Touch、Vision + Touch + Recovery 三组的扰动恢复率分别为 50.00%、49.56%、86.44%。

## 第一次运行

从 GitHub 仓库的 Releases 获取 UMI_GraspRecovery_Compact.zip，或向项目负责人索取。下载到 Downloads 后在克隆的仓库根目录执行以下命令。第一条只恢复被 Git 忽略的实验文件并校验原包，不覆盖源代码。

```bash
python3.12 restore_assets.py "$HOME/Downloads/UMI_GraspRecovery_Compact.zip"
cd research
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./env.sh verify_release.py
./env.sh sample_trial.py --seed 17 --out sample_run
```

先看报告和 results/main.csv。复跑需要可用的 OpenGL。每次选择新的输出目录。完整原始图像与逐回合物理轨迹另存于 Full 包。建议保留现有基线，新建分支开展实验。后续可优先补做仅视觉加恢复示范组，沿用原训练预算。

## 项目材料

视频、浏览器和模型权重在恢复轻量包后可用。下方视频路径供本机打开。


这是 UMI L10 的 MuJoCo 仿真研究。先看 [12 页研究报告](research/output/pdf/GraspRecovery.pdf) 和 [三组策略对照视频](research/media/comparison.mp4)，再打开 [交互浏览页](research/media/explorer.html) 查看任一组配对轨迹。训练示范对照见 [教师示范视频](research/media/demonstrations.mp4)。

[研究目录的说明](research/README.md) 包含环境部署、模型推理、数据字段、结果复算和从头训练命令。使用命令前请进入 `research`。原始模型及其资源位于 `sim`，许可见 `sim/LICENSE`。原始项目的介绍单独保留在 `ORIGINAL_README.md`，本次训练与分析均使用新增研究代码。

