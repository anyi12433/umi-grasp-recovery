# 双指触觉与抓取恢复

这是 UMI L10 的 MuJoCo 仿真研究。先看 [12 页研究报告](research/output/pdf/GraspRecovery.pdf) 和 [三组策略对照视频](research/media/comparison.mp4)，再打开 [交互浏览页](research/media/explorer.html) 查看任一组配对轨迹。训练示范对照见 [教师示范视频](research/media/demonstrations.mp4)。

[研究目录的说明](research/README.md) 包含环境部署、模型推理、数据字段、结果复算和从头训练命令。使用命令前请进入 `research`。原始模型及其资源位于 `sim`，许可见 `sim/LICENSE`。原始项目的介绍单独保留在 `ORIGINAL_README.md`，本次训练与分析均使用新增研究代码。

**Compact** 含完整研究代码、140 条演示、15 份最终权重、18,000 条验证与测试记录的结果表、主实验的同步曲线、报告和视频案例。**Full** 包含 Compact 的全部材料，另含逐回合物理轨迹和主测试、验证集的全部三路图像。选择一个版本解压即可。在此目录运行 `shasum -a 256 -c SHA256SUMS` 可以检查每个文件。
