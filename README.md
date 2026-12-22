# UMI 抓取恢复实验 · 队友接手

代码基于 MuJoCo 4.1.0、Python 3.12、PyTorch 2.7。主实验共 5,400 回合。Vision、Vision + Touch、Vision + Touch + Recovery 三组的扰动恢复率分别为 50.00%、49.56%、86.44%。

## 第一次运行

[下载模型与示范包（249 MB）](https://github.com/anyi12433/umi-grasp-recovery/releases/download/v1.0/UMI_GraspRecovery_Compact.zip) · [查看版本说明](https://github.com/anyi12433/umi-grasp-recovery/releases/tag/v1.0)。下载到 Downloads 后在克隆的仓库根目录执行以下命令。第一条只恢复被 Git 忽略的实验文件并校验原包，不覆盖源代码。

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

- [12 页研究报告](research/output/pdf/GraspRecovery.pdf) · [主实验数据](research/results/main.csv) · [配对差异](research/results/differences.csv)
- 恢复轻量包后，本地打开 `research/media/explorer.html` 查看配对轨迹，播放 `research/media/comparison.mp4` 和 `research/media/demonstrations.mp4` 查看三组策略与教师示范。
- 完整原始图像和逐回合物理轨迹由项目负责人另存，不影响示例复跑和基于示范重新训练。

[研究目录的说明](research/README.md) 包含环境部署、模型推理、数据字段、结果复算和从头训练命令。使用命令前请进入 `research`。原始模型及其资源位于 `sim`，许可见 `sim/LICENSE`。原始项目的介绍单独保留在 `ORIGINAL_README.md`，本次训练与分析均使用新增研究代码。

