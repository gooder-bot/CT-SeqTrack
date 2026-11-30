# V41 四候选前景支持中心修正

KITTI Car 的跟踪器在 q0 做完原有解码后，利用已采到的当前点校正位置，再交给 B3 选框和写入。第四槽仍提供独立的局部投票框。正式比较使用 11 月 27 日四候选训练的同轮结果，新增一组 scratch 训练。[单组配置](../cfgs/ct_seqtrack/41_support_center_kitti.yaml)

## K0 冷启动与自车里程计

下一轮有独立的 [K0＋OXTS 配置](../cfgs/ct_seqtrack/41_support_center_k0_odometry_kitti.yaml)，继承六点约束、Support-Center 和既有训练配方。在下方正式训练命令中替换 `--cfg`，为 `--log_dir` 指定新的运行目录，沿用同一套历史与回放文件。也可以在原 Support-Center 命令上加 `--v41_k0_odometry`；成对关闭用 `--no-v41_k0_odometry`。训练主流、整轨辅助流和 dev/test 均经同一选框步骤。

四槽选完后，首框模板和当前模板都不足三个点、且首框之后从未有过可信写入时，才检查原选 q0 或局部票的支持。支持来自当前采样、原始 ID 去重、预测前景概率 ≥0.5 且位于最终候选框内的点。支持恰为零时，优先取去重后仍有效的 B1 槽，否则取有效的 trusted propagation 槽。两个传播槽都不可用时保持原选。

把上一次 accepted 中心当作世界系中的静止点，由前后两次物理扫描的 OXTS 位姿和 `Tr_imu_velo` 投影到当前 Velodyne，再减去本次解码的 anchor。比较传播框和原选框到该参照的水平距离，严格更近才改选，平手保持原选。传播框成为当前输出并进入后续历史与搜索；这次传播的可信写入资格为假。GPS/IMU 是本配置额外使用的传感器。逐帧 JSON 的 `k0_odometry` 记录原选槽、是否有机会、是否改选，以及有机会时的传播槽和两个距离（米）。[选框](../models/ct_v41/local_vote.py) · [位姿转换](../datasets/kitti_odometry.py)

默认从 KITTI 的 `training/oxts/0000.txt` 至 `0020.txt` 读位姿。另存时，`--v41_oxts_path` 可指向含这些文本的目录或官方 `data_tracking_oxts.zip`。正式运行将各场景 OXTS 内容的 SHA-256 写入 manifest 和 checkpoint，恢复时按内容核对。关闭 K0 的对照沿用原有输入。[KITTI Tracking 数据](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)

冻结权重的复核入口可分别运行 E58、E59。下例使用默认 OXTS 目录；若归档 CSV 在另一位置，可替换 `--reference_frames`。该参数逐一比对 6,304 个预测步的原选槽、最终槽、写入、触发及机会帧的两项距离。省略该参数仍会核对总体 S/P、严重漂移数和改选的物理扫描。

```bash
python tools/check_v41_foreground_containment.py --epoch 58 --devices 0 --v41_k0_odometry --reference_frames artifacts/ct_checks/20261130_k_cold_search_followup/ego_e58.csv
python tools/check_v41_foreground_containment.py --epoch 59 --devices 0 --v41_k0_odometry --reference_frames artifacts/ct_checks/20261130_k_cold_search_followup/ego_e59.csv
```

此前冻结权重的实验原型在两个 Test 轮次均仅改选 0019/63 的 554–557 帧。E58 的 >10 m 帧由 141 降至 25，E59 由 344 降至 203。训练场景 87 条自然冷首框的同类对照中，原生、K0、K0＋里程计分别有 15、766、359 个 >10 m 帧。该配置保留为独立实验臂，其新训练结果需另行测量。[研究台账](../artifacts/ct_checks/20261130_k_cold_search_followup/REPORT.md)

## Decoder 前的六点前景包容约束

当前 Support-Center 配方默认启用 `v41_foreground_containment: true`。训练主路、整轨辅助流和在线评估都在 B0 输出之后、Decoder 查询之前使用同一条规则。其他 V41 配方可以显式开启。新训练做关闭对照时，在 YAML 中设为 `false`，或给 `main.py` 添加 `--no-v41_foreground_containment`。正式 checkpoint 评估及续训使用与保存时相同的开关；下方复核入口支持在同一份历史 E58 权重上切换。

当前帧先按原始点 ID 去重。取 B0 预测前景概率 ≥0.5、在粗框车体坐标三轴 ±0.85 倍首框 L/W/H 内的点。至少 6 个支持点时，按轴取 10% 和 90% 的舍入顺序统计量，选出包住这段回波所需的最小中心位移。已经包住回波、或单轴区间宽于车身的轴取零。位移按 L/W/H 的 0.20、0.20、0.15 限幅，再乘 `n/(n+6)`。原始航向及尺寸沿用 B0 与首框。计算只复用现有点、掩码和前景概率。[几何实现](../models/ct_v41/observation.py) · [前向接入](../models/ct_v41/model.py)

Decoder 的当前八角点、B1 相对编码和局部取点位置一起跟随新中心。B0 直接损失、Support-Center 的粗框特征以及 B3 继续读取原始观测。训练时只把算出的几何位移视为常量，Decoder 到 B0 粗中心与航向的原有梯度保留。开启 full 评估记录时，预测行包含 `diagnostic_containment_count`（去重支持点数）和 `diagnostic_containment_offset`（锚点平移后公开坐标轴的 XYZ 位移，米）。

**冻结 E58 的原生推理复核。** 下列入口从已核对 SHA-256 的原始 E58 只加载模型权重和拟合系数，使用本版正式 tracker、KITTI Test 的原始排程及递推提交，打印 S/P 和 >10 m 帧数。完整训练恢复与同源码正式评估继续走 `main.py --checkpoint`；历史原运行对应提交为 `f3184cf`。在具备项目 CUDA/FA2 环境及 KITTI 数据的机器上从项目根目录运行：

```bash
python tools/check_v41_foreground_containment.py --devices 0 --path /home/lishengjie/data/cxtrack/training
python tools/check_v41_foreground_containment.py --devices 0 --path /home/lishengjie/data/cxtrack/training --no-v41_foreground_containment
```

工具默认定位 `output/20261128-v41-support-center-kitti-lr1e-4-step20-gamma01-gpu1-round2/formal_checkpoints/epoch=058.ckpt`，可用 `--checkpoint` 指向同一文件的其他位置。之前冻结原型的 A40 参照为开启 **72.4580 / 85.7044、141 帧**，关闭 **70.5884 / 83.3889、244 帧**。这些是探索性 Test 数据。本次正式接入的实测须以复核工具的实际输出为准。[六轮研究报告](../artifacts/ct_checks/20261130_containment_robustness/REPORT.md)

## 正式训练

在服务器主项目拉取本版代码后，从下面的目录启动一组训练。示例使用物理 GPU 1，每轮评估 KITTI test。日志和权重写进 `output/` 下本次实验的目录。

```bash
project=/home/lishengjie/study/lcyu/CT-SeqTrack
cd "$project" && \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python -u main.py \
  --cfg cfgs/ct_seqtrack/41_support_center_kitti.yaml --devices 1 \
  --eval_split test --check_val_every_n_epoch 1 \
  --log_dir "$project/output/$(date +%Y%m%d)-v41-support-center-kitti-lr1e-4-step20-gamma01-gpu1" \
  --path /home/lishengjie/data/cxtrack/training \
  --v41_history_bank "$project/artifacts/ct_checks/v41-test-pair-ready-odnbYGul/artifacts/ct_checks/v41_history_pair/history_e57.json" \
  --v41_q0_replay_manifest "$project/artifacts/ct_checks/20261128_ideas_review/q0_prefixes.json" \
  --v41_local_prefix_bank "$project/artifacts/ct_checks/20261128_ideas_review/uniform_e60.sqlite"
```

训练使用 seed42、B16、workers4、60 轮和 1/4/4/8 递推窗口。初始学习率为 `1e-4`，每完成 20 轮乘 0.1。每轮评估完整 test，E58–60 输出完整诊断。恢复时将上面的 `--log_dir` 指向原运行目录，并传入 `--checkpoint "$RUN/formal_checkpoints/epoch=NNN.ckpt"`。独立评估载入同源码同配置的 checkpoint，使用新的输出目录。

## 单帧计算与训练边界

- 坐标以原始 q0 车体系表示，除以首框 L/W/H。取三轴绝对值均不超过 0.8 的当前点，按原始点 ID 去重。记预测前景概率至少 0.5 的个数为 n，至少 0.85 的个数为高置信点数。
- 高置信点至少 10 个时，42 项特征描述可见点分布、粗框、运动先验、历史位置和视线。三个回归输出以米计，分别限幅到 0.65、0.38、0.30，再乘 0.5 × n/(n+6)，将偏移旋回并加到 q0 中心。局部票以这个 q0 为种子生成一次。
- 其余情况先由原 q0 生成局部票。如果当前观测和局部票均有效，且两中心三维距离 ≤1 m，将 q0 中心朝局部票移动中心差的 30%。航向沿用原 q0。B3 对最终四框各自取支持点、打分并提交。无梯度评估将局部框和前三槽胜者的形状匹配放在同一批里，每个框独立计算框内成员。
- 每轮从现有训练集自然整轨辅助流收集原始 q0 的特征。n≥3 的样本参与拟合，目标为标注中心与原始中心在原 q0 轴上的三维修正量。实际采到目标点的样本权重为 1，其余为 0.25。按原型使用标准差下限 0.04、标准化截断 ±4、岭惩罚 0.018 和 8 次 Huber 迭代，Huber 转折点为 0.18 m。原 q0 的直接位置监督作用于原始输出，B3 的 S/P/T、收益门和 q0 的质量监督都使用最终几何。
- 第一轮沿用原 q0。第 k 轮验证和该轮保存权重都使用本轮已生效的系数；本轮辅助流新拟合的系数从第 k+1 轮起生效。两组系数随 checkpoint 保存。标注只在拟合或计分时读取。summary 与 full 逐帧记录中的 `support_center` 给出实际分支、前景和高置信点数、修正前后的锚点相对中心及投票到种子的距离。局部票无效时该距离为 null。

## 工程验收

在 A40 上用 16 条真实 KITTI 短训练轨跑两轮，每轮 468 个主路样本、29 个辅助样本、30 次 Adam 更新。第一轮拟合 19 行，第二轮启用这组系数并拟合 15 行。从第一轮 checkpoint 恢复后，与连续训练逐轮比较，442 个模型状态张量、1,041 个 Adam 状态张量、学习率调度和评估逐帧记录全部相同。第二轮共 28 个预测步，其中 26 步实际启用稀疏融合。[训练与恢复](../artifacts/ct_checks/20261128_v41_support_upgrade-b80z4Mth/final/smoke.json) · [逐帧对账](../artifacts/ct_checks/20261128_v41_support_upgrade-b80z4Mth/final/smoke_rows.json)

在 A40 上用最终源码重放完整 KITTI Car test。跟踪器输入只保留在线字段。6,304 个预测步的选槽、可信写入、IoU、中心误差和逐帧 S/P 与冻结原型逐值一致。其中 99 步保留原 q0，5,558 步走密集修正，647 步走稀疏融合。[逐帧核对结果](../artifacts/ct_checks/20261128_v41_support_upgrade-b80z4Mth/final/switch.json)

在 A40 上用 4 条 dev 轨迹做单目标计时，每条预热 8 步、计时 24 步。同一步复制相同跟踪前态，交替执行三个版本，时间覆盖组批、前向与状态提交。旧版、仅形状合批和完整新版的 P50 分别为 70.65、69.10、71.32 ms，P95 分别为 124.13、118.89、119.37 ms。相对旧版，合批和完整新版的配对中位差分别为 −1.90 和 +0.20 ms。三个版本的单步增量显存峰值均为 24.44 MiB。[96 组成对计时](../artifacts/ct_checks/20261128_v41_support_upgrade-b80z4Mth/final/bench_b1.json)

在同一张 A40 上做满 B16 复测，预热 8 批，计时 32 批、共 512 个端点。与旧版相比，仅形状合批每批的配对中位耗时减少 4.46 ms，完整新版增加 2.13 ms。三个版本的单步增量峰值均为 504.01 MiB。此次旧版与新版都出现秒级长尾，P95 分别为 1,821.74 和 2,370.64 ms，实测吞吐为 45.29 和 31.39 端点/秒。此次测速支持减少形状计算开销，尚未显示完整新版有稳定的吞吐收益。[满 B16 计时](../artifacts/ct_checks/20261128_v41_support_upgrade-b80z4Mth/final/bench_b16_test.json)

在 RTX 4060 上对同一批输入运行合并坐标变换前后的中心修正。1,020 个样本的 42 项特征、修正框和分支逐位一致。每种批量计时 160 对，B1 和 B16 的配对中位耗时分别减少 0.92 ms 和 0.94 ms；B16 P95 从 4.40 升至 5.16 ms。该计时只覆盖中心修正。[原始计时与输入检查](../artifacts/ct_checks/support_center_wsl_latency/merged_timing.json)

## 固定结果比较

将 `RUN` 设为要比较的 Support‑Center 训练目录。结果中的 `baseline_decoder_seed` 和 `trial_decoder_seed` 记录两组使用的查询起点。新默认配方与 11/27 基线的差值包含 Support-Center 和前景包容约束两项变化；复现原单因素比较时，训练对照组传 `--no-v41_foreground_containment`。在上述服务器源码目录执行下列命令。

```bash
/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python tools/compare_v41_support_center.py \
  --run "$RUN" --baseline "$project/output/20261127-v41-uniform-local-vote-kitti-lr1e-4-step20-gamma01"
```

旧正式台账的 E60 为 **70.4429 / 82.8483，336 个 >10 m 预测帧**；E58–60 均值为 **70.7046 / 82.9692，平均 332.67 个 >10 m 预测帧**。比较器按物理帧配对，两序列共 120 轨、6,304 个预测步，S/P 计入 120 个合法首框。报告逐轨变化、两场景、去掉最大 Success 净贡献轨，以及分别去掉 0020/122 和 0020/123 的结果。

冻结 E42 的探索性原型从 70.9075 / 83.2951 到 71.2469 / 83.4009，>10 m 预测帧从 329 到 286。其中 42 个减少的严重漂移帧来自 0020/123；去掉该轨，S/P 差为 +0.23 / −0.09 个百分点。“单做半强度中心修正”的既有对照为 71.2368 / 83.3554、328 帧。该权重与路线曾用 test 选择。新正式训练的分数和论文结论以固定轮次的逐轨比较为据。[冻结原型与逐轨敏感性](../artifacts/ct_checks/20261128_v41_b0_route_pilot/REPORT.md)
