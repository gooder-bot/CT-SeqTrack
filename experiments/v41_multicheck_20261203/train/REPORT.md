# Adam foreach 的多权重训练对照

五个起点上的 foreach 和原 Adam，各自 50 次更新后，全部 347 个参数与 95 个模型缓冲区逐元素相同。250 个配对更新的观测字段和 RNG 均相同。所有模型均确实发生更新；各对实际进入 single-tensor / multi-tensor 更新分支各 50 次。这个结果覆盖 PyTorch 2.0.1+cu118、真实主辅工作量和被测的五个窗口。完整训练从初始化到最后一轮的成绩仍需另证。

五个 epoch 边界各自独立启动原 Adam 和 foreach Adam。每臂真实更新 50 次，固定 KITTI Car Train 0000–0016、32 query、B16、主辅采样器和状态提交。运行起点覆盖两种四候选配置、三个训练 run 和四档实际学习率。四个 11 月 30 日的 donor 来自当前执行源码，使用原生 checkpoint 加载。11 月 28 日 round2 E58 使用先前已验证的六点约束加 K0 工程配置，在同一份历史模型、矩和 RNG 上模拟下一轮训练窗口。

| Donor | 更新窗口 | LR | 主端点／辅端点 | 前景六点 / K0 |
|---|---|---:|---:|---|
| round2 E58 | E59 前50步 | 1e−6 | 800 / 48 | 开 / 开 |
| K0 E10 | E11 前50步 | 1e−4 | 800 / 80 | 开 / 开 |
| K0 E30 | E31 前50步 | 1e−5 | 800 / 64 | 开 / 开 |
| K0 E52 | E53 前50步 | 1e−6 | 800 / 80 | 开 / 开 |
| 六点 E63 | E64 前50步 | 1e−7 | 800 / 64 | 开 / 关 |

每一对都预先核对 donor 文件 SHA-256、数据身份、历史和前缀账本、全模型、优化器、调度器与 epoch-end RNG。模型配置、epoch 起始的门系数提升、StepLR、Adam 的 betas=(0.5,0.999)、eps=1e−6、wd=0 和 PyTorch 2.0.1+cu118 的确定性配置沿用项目。保持原版 CPU step 计数器，明确指定 foreach 的开关，fused 始终关闭，记录实际进入的低层 Adam 实现。

按自然训练顺序在每个更新后保存逐组 SHA-256。39 类字段包括全参数梯度、参数、一二阶矩、计数器、所有模型缓冲区、逐项与组合损失，以及主辅各自的输入、候选、支持掩码、选槽、可信位置、速度和提交字段；辅助批只在自然插入时存在。每步还核对实际端点顺序与 RNG。窗口末尾单独导出 442 个 CPU state_dict 项（347 个参数和 95 个缓冲区），逐张量逐元素核对，并确认两臂的最终模型都已偏离 donor。最终短窗状态保留当时模型的正式门、BN 与校准缓冲区；后续跟踪评价独立从合法首框启动。逐份结果见 [训练账本](paired.json)，完整 Test 分数见上级总报告。

## 选择 foreach 或原 Adam

以下命令在隔离副本中从同一 K0 E30 分别运行 50 个真实更新。用 `--arm foreach` 开启，用 `--arm original` 回到原实现；为每臂提供新目录。每臂完成后可在 `measurement.json` 的 `dispatch` 核对 50 次 `_multi_tensor_adam` 或 `_single_tensor_adam` 调用。

```bash
cd /home/lishengjie/study/lcyu/experiments/v41_checkpoints_20261203_mSd3Ty/repo
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python
W=experiments/v41_multicheck_20261203/train/window.py
"$P" "$W" --donor k0_e30 --arm foreach  --steps 50 --out ../results/my_e30_foreach
"$P" "$W" --donor k0_e30 --arm original --steps 50 --out ../results/my_e30_original
```

接入自己的恢复训练入口时，沿用当前 Adam 对象。在 Lightning 已恢复优化器和调度器、第一笔更新之前，按实验代码调用 `select_backend(optimizer, "foreach")`。该函数把 `optimizer.defaults` 和每个已有 `param_group` 的 `foreach` 设为 `True`、`fused` 设为 `False`，在被测环境中保留原有 CPU step 计数器的数值与位置以及两阶矩。恢复时 checkpoint 会加载其保存的参数组标志，因此开关应放在加载之后。回退使用同一位置的 `select_backend(optimizer, "original")`，两项标志均为 `False`。上述命令是独立实验入口；正式训练仍默认使用原 Adam。[调用位置](window.py) · [开关实现](../../v41_lowcost_20261203/b/adam_window.py)

## 两臂配对复核

在服务器本轮隔离源码根目录执行。指定新的输出目录，指定某个 donor 可以单独复核该对。所有 donor 和 SHA-256 已固定在 window.py。完成某一对后，updated.pt 可送入上级 Test 评估入口。训练审计期间的逐步 CPU 拷贝和散列会增加耗时，禁止用这组时长计算 foreach 的吞吐。

```bash
export CUDA_VISIBLE_DEVICES=1
E=experiments/v41_multicheck_20261203/train
OUT=../results/new_train bash "$E/run.sh" k0_e30
P=/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python
"$P" "$E/compare.py" ../results/new_train --donor k0_e30 --out ../results/new_train/k0_e30.json
```

独立训练计时使用同一工具的 `--timing-only --steps 50`，全程关闭逐步审计，先预热10个完整事务，再在 CUDA 同步的起止边界之间运行50个正常更新。计时与模型评分独立。
