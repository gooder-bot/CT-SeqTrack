# A · PointNet 推理折叠初筛

E58 严格加载后，在 A40 上用 PyTorch 的 `fuse_conv_bn_eval` 和 `fuse_linear_bn_eval` 建立 B0 的评估副本。Seg 的 9 个、Mini 的 4 个、Feature 的 9 个逐点卷积和 Mini 池化后的 2 个全连接均使用该权重自身的 BN running statistics。coarse head 的两个 BN 保留原实现。逐点块保留 `(conv, Identity, relu)` 三元组，使 packed 的 `project_rows()` 直接读取融合权重。masked fallback 由已有 `masked_sequence()` 将含偏置的无效位置归零。两条路径共用原来的点集、池化和输出接口。

同一物理 GPU 串行对照四条既定 Test 轨迹第 4 个预测的 B=1 合法前态。每个范围每臂预热 16 次、测量 64 次，按轨迹和轮次交换顺序。模块范围取 CUDA event，在线墙钟另跑一轮，用同步边界包含热缓存读取、准备、传输、原生推理和状态提交。归一化、精度、TF32、FA2 与 `no_grad` 设置沿用基线。配对探针保留两个 B0 副本，激活增量峰值从每次开始时的 CUDA allocated 用量计起，因此能跨臂比较。

| 范围 | 原始 p50 | 折叠 p50 | 配对中位差 | 折叠更快／更省 |
|---|---:|---:|---:|---:|
| Seg，ms | 2.056 | 1.714 | −0.343 | 64/64 |
| Mini，ms | 1.368 | 1.197 | −0.169 | 62/64 |
| Feature，ms | 2.537 | 2.228 | −0.312 | 63/64 |
| 三个模块之和，ms | 5.946 | 5.110 | −0.843 | 64/64 |
| 在线单帧，ms | 45.360 | 44.966 | −0.739 | 47/64 |
| 单帧激活增量峰值，MiB | 7.265 | 7.015 | −0.250 | 32/64 |

两个顺序的在线配对中位差是 −0.751 和 −0.708 ms。四个不同前态各自的中位差为 −0.809、−0.941、−0.564、+0.021 ms。激活增量峰值的最大观测为 8.266 和 7.766 MiB。这些范围的模块均有局部收益，四个前态中有三个体现出端到端节省。

| 固定有效点数 | 前景概率最大绝对差 | B0 粗框 | source tokens | q0 | 四候选 | 最终输出框 |
|---:|---:|---:|---:|---:|---:|---:|
| 86 | 2.24e−7 | 5.66e−7 | 1.67e−6 | 2.54e−5 | 2.54e−5 | 0 |
| 7 | 6.40e−10 | 1.04e−7 | 1.19e−6 | 2.92e−5 | 7.43e−5 | 0 |
| 1 | 5.46e−12 | 1.19e−7 | 1.07e−6 | 4.80e−8 | 4.77e−7 | 0 |
| 0 | 0 | 0 | 0 | 0 | 0 | 0 |

86、7 点分别有一个 q0 分量超过项目既有 `rtol=1e-4, atol=1e-5`，四候选对应各有一个分量超限。四例的候选有效性、选择、模板就绪、提交资格和支持掩码相同。两臂的正常与稀疏样本均实测 5 次 packed block、3 次 GroupMax、4 次 UniqueRestore、9 次 FA2。零点、单点走 masked fallback；无效点和空 token 均保持精确零。闭环采用结论以总报告为准。

## 复现

在隔离源码副本根目录执行。每次为 `--out` 使用新目录。

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
P=/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python
"$P" -m experiments.v41_lowcost_20261203.a.run screen --out ../results/a/screen_rerun
"$P" -m experiments.v41_lowcost_20261203.a.summarize ../results/a/screen_rerun
```

原始记录见 [固定输入及快路计数](screen/fixed.json)、[逐次配对数据](screen/timings.json) 和 [环境与解析配置](screen/setup.json)。
