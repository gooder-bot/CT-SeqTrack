# C · FA2 输出精度转换与回填

建议在已验证的 E58 单帧推理启用 C。固定四个前态的 B=1 在线墙钟平均从 52.563 降至 51.901 ms，减少 1.26%。完整 KITTI Car Test 共 120 个合法首框、6,304 个预测帧，基线和 C 的原始分数均为 **72.78019934779573 / 86.21575323572547**。九层 FA2 在 678 批中共走优化路径 6,102 次，失败数为 0。训练沿用原实现。B16 的在线吞吐收益尚未证实。

## 为什么选回填

冻结同一份含 Support-Center 的 round2 E58 权重，沿用 32 query、原六点约束、K0、FP32 投影和 BF16 FA2。在 Test 正常递推的第 29–32 批采 PyTorch CPU/CUDA 短 trace。下表为单批范围内归属的 GPU kernel 时间总和，包含嵌套分组计算。各数值不能直接相加解释墙钟。[B1 profile](single.json) · [B16 profile](batch.json)

| 源代码范围 | B1 ms/批 | B16 ms/批 |
| --- | ---: | ---: |
| Mini 前景取权、乘法及原分组 max | 0.0123 | 0.2855 |
| 两轮局部票的 mask、softmax、乘法和加权求和 | 0.0615 | 0.0870 |
| 九次 FA2 的 Q/K/V 打包和 BF16 转换 | 0.2100 | 1.6310 |
| 九次 FA2 的输出 FP32 转换和回填 | **0.3285** | **1.1898** |

输出回填在 B1 三个方向中开销最明显，且能复用原有 `_restore_unique` 内核。B16 的输入打包开销更大，需要同时处理 Q/K/V 三份输入、两种索引及不同长度，本轮只改最有把握的一个位置。每个 trace 的 4 批均实测到 36 次 FA2、12 对 `_partial_max` / `_finish_max`、16 次 `_restore_unique`；它们属于原有快路。

## 实现与开启

原实现先把 BF16 结果转 FP32，再建零张量并调用函数式 `index_copy`。C 创建独立 FP32 零张量，让已有 Triton scatter 读取 BF16 行并直接写 FP32 有效槽，其余位置保持零。仅对本 decoder 生成并记录身份、版本、范围的唯一槽索引启用，手工构造或改动的索引沿用原始检查。每次独立分派保留 FP32 投影、原 FA2 mask、dropout 和 determinism。实验只在 `eval()` 与 `no_grad()` 下运行。既有空输入路径直接返回，无新 kernel。[可读补丁](fa2_restore.patch) · [单实例开关](scatter.py)

已加载同一 E58 的评估模型调用一次以下代码。保持原来的 `no_grad` 推理上下文。新进程省略 `enable` 即恢复基线。`enable` 校验原版文件的 Git blob，在临时副本应用补丁，并只绑定当前模型的两个方法；正式源码、权重、其他模型实例均保持原状。

```python
from experiments.v41_lowcost_20261203.c.scatter import enable

host.eval()
counts = enable(host)
# 正常递推之后读取 counts['calls']、counts['failed']。
```

## 固定输入与真实单帧

在正常、7 个有效点、1 个有效点、全空的相同输入上，15 项观测/候选/支持/门控/最终框输出逐元素相等，C 分别执行 9、9、9、0 次。9 份真实 FA2 返回值的整个回填张量按 FP32 位模式比较一致。独立八轨迹面板 833 个预测步，然后完成全 Test；逐帧闭环比较见总报告。[固定输入与模块原始记录](fixed.json)

| A40 GPU1，B1 | 原始 | A | C | A+C |
| --- | ---: | ---: | ---: | ---: |
| 完整单帧均值，ms | 52.563 | 51.561 | 51.901 | 50.830 |
| 端到端峰值分配，MiB | 68.458 | 67.958 | 68.458 | 67.958 |
| 峰值超出当前常驻分配，MiB | 8.266 | 7.766 | 8.266 | 7.766 |

四个真实前态分别从轨迹首框获得。同一前态下平衡四臂的先后位置和相邻顺序。每臂预热 16 帧，计 64 帧，包含取原始行、准备、传输、前向、状态提交、释放和流同步。物理 GPU1 在正式窗口的三次监控采样中仅见本进程，主机和存储与 GPU0 的任务共享。C 在原先跑的 32 对中快 26 对，在原后跑的 32 对中快 18 对。对 64 对取逐帧差的中位数，C 比原少 0.479 ms，A+C 比原少 1.609 ms，比 C 少 1.142 ms。组合同样继承 A 的闭环变化，单凭速度不能决定采用。[四臂逐帧墙钟和显存](timing.json)

局部微测每组预热 12 次、计时 70 次。B1 的 9 次回填按正/反顺序分别从 1.258/1.270 降至 0.523/0.535 ms，微测总峰值减少 0.60 MiB，B1 完整单帧总峰值由其他阶段决定。另一次按四个长时间块测的早期原型，端到端速度差远大于局部收益，最终结论使用四前态平衡顺序的清洁补丁测量。[模块计时](fixed.json) · [早期原型记录](bench1.json)

## B16 短窗与首次成本

B16 原/C/C/原四窗重新从 Test 起点递推，逐窗预热 12 批、计 50 满批，各 800 个端点，分母含迭代器取数至状态提交和每批流同步。九次回填由 1.837/1.843 降到 0.561/0.553 ms，真实端到端第一对原 156.413、C 193.369 ms/批，倒序一对 C 174.985、原 167.130 ms/批。每个 C 窗使用优化路径 450 次。四窗峰值分配均为 655.393 MiB，同卡另有 `train_window.py p3_B`。此次未观测到 B16 端到端收益，保留其默认实现。[B16 原始墙钟与同卡 PID](bench16.json)

清洁补丁的 B1 进程首次调用花 2.307 秒，B16 的另一个进程为 21.2 ms，均包括内核特化装载等冷启动，不能拆成纯编译时间。每个进程首帧的 9 次调用仅第一次增加 1 个进程内缓存键。另用 16 个真实 B16 批独立普查每次 C 调用前后的 Triton 缓存，144/144 次实际回填、每次 256–7,338 行；首次新增 1 个特化键，后续 143 次无新增。完整 Test 未插入缓存观测。早期原型首次为 3.707 秒。首次成本从稳定计时中单列。[逐次缓存记录](jit.json)

## 复测

在服务器隔离实验源码根目录执行。`ACTIVE` 指向已有权重、KITTI 配置和测试依据的仓库。每个新结果目录使用未占用的路径。

```bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
P=/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python
C=experiments/v41_lowcost_20261203/c
ACTIVE=/home/lishengjie/study/lcyu/CT-SeqTrack
OUT=$(mktemp -d ../results/restore-XXXXXX)
"$P" "$C/hotspot.py" --active-repo "$ACTIVE" --output "$OUT/profile_b1.json" --batch-one
"$P" "$C/hotspot.py" --active-repo "$ACTIVE" --output "$OUT/profile_b16.json"
"$P" "$C/paired.py" --out "$OUT/balanced"
"$P" "$C/summary.py" "$OUT/balanced"
"$P" "$C/bench.py" --active-repo "$ACTIVE" --batch --steps 50 --output "$OUT/bench16.json"
"$P" "$C/jit_census.py" --active-repo "$ACTIVE" --out "$OUT/jit.json"
```
