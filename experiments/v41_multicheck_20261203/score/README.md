# Adam foreach 更新后的完整 Test

从每个 donor 的原 Adam 与 foreach 分支分别读取 `updated.pt`。这是连续训练 50 步后导出的模型，轮次标签沿用当前训练轮，未进行轮末重新拟合。评估进程校验 donor 文件、执行源和更新后模型摘要；严格载入所有参数、BatchNorm 统计、局部票拟合系数、Support-Center 的 active/pending 拟合系数，并验证装入的模型摘要与更新前不同。

每个分支启动独立进程。两次评估均从给定首框重新初始化，使用相同的 32Q、Test 原生 batch=16 轨迹排程、物理 GPU、隔离 RNG 和诊断口径。只在原生状态提交完成后读取采样 ID 摘要、候选选择、支持 ID、可信位置、速度和搜索原因。Test 的当前真值在预测与提交后用于计分。闭环从 Test 0019–0020 取得 120 个初始化及 6,304 个预测，包含单帧轨 0020/94。

在隔离 repo 中复跑一对已生成的 checkpoint，可使用新的结果目录。

```bash
CUDA_VISIBLE_DEVICES=0 SCORE_RESULTS=../results/score_repeat \
  bash experiments/v41_multicheck_20261203/score/pair.sh k0_e30
```

脚本从 `../results/train/<donor>/{original,foreach}/updated.pt` 装载模型，支持 `round2_e58`、`k0_e10`、`k0_e30`、`k0_e52`、`six_e63`。两次完整回放结束后，按物理轨迹和扫描号对齐所有逐帧记录，以原生精度重新计算 S/P，并输出 `pair.json`。若训练模型相同，两次回放仍然独立运行。拟合缓冲检查和预测日志均不触发 Test 侧训练、拟合或阈值更新。
