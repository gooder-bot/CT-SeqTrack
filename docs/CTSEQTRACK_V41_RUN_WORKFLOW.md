# V41 v4 运行流程

同一 exec v4 的工程修订由运行清单中的源码 SHA 区分。复测两个 v4 工作树时可用 `tools/benchmark_v41_training.py --revision-pair v4-v4`；`--equivalence only` 会逐值核验采样到的主辅步骤、损失、梯度、BN 和提交状态。同 run 的恢复和评估使用该 run 原始 SHA 对应的源码。[二次复核和 GPU 1 实测](../artifacts/ct_checks/20261120_v41_v4_recheck/REPORT.md)

2026-11-20 起，两个 Full YAML 从头启动都使用 `v41_execution_revision: v4`。v4 在 KITTI 多 worker 主流提前准备独立窗口首行，后续帧消费主进程的实际预测。三路 PointNet 以 FP32 有效行执行，归一化仍使用真实点。运行清单记录 CPU 几何后端及 NumPy、Numba 版本；这些信息进入恢复身份。已有 v3 训练和评估请使用对应清单的原始源码。

本次 v4 修订沿用现有启动命令。Linux、NVIDIA SM 8.x、Triton 2.0.x 的 FP32 路径按需编译 B0 分组 max 与回填算子，首次使用包含 JIT 耗时。节点仅有版本化驱动库时，进程可从 CUDA toolkit 的 `lib64/stubs` 补充编译器的链接搜索路径。CPU、未支持的工具链和外部提供的点槽索引继续使用 PyTorch 实现。主流和辅助流各自创建一次前向校验作用域，尺寸与帧时间的校验记录在前向结束时释放。[实现及组合验收](V41_TRAINING_PERF.md)

**新训练（2026-11-20 起）：** 启动时显式传 `--eval_split test --check_val_every_n_epoch 1`，每轮只评 KITTI test 0019–0020，不跑 dev。下方 q0 A/B 的 `dev_args` 仅用于复现 11 月 18 日已启动的实验，不用于后续新实验。

**2026-11-18。当前 q0 两组均已从头启动。** 北京时间 18:26:18 的留档显示，`uniform` 和 `inverse_lwh` 同用物理 A40 GPU 0，分别完成首轮的 1,880/4,771 和 1,913/4,771 个主步。两份 manifest 记录相同的源码 `b819e76`、执行身份与初始参数。该快照只覆盖首轮训练，v3 的整轮耗时与固定开发集 S/P 仍待后续产物。[运行父目录、清单及日志快照](../artifacts/ct_checks/20261118_v41_live_speed_1814/measurements.json) · [吞吐计时边界](../artifacts/ct_checks/20261118_v41_live_speed_1814/REPORT.md)

11 月 18 日启动的 Full 使用 `v41_execution_revision: v3`。B1 保留物理时间运动、不确定度及训练侧多步位移监督，原权重 0.05 的 acquisition 损失和全云标签已退役。主训练 GT10 以实际 ROI 完整包含为条件，辅助整轨与评估以真实点云搜索。已完成的 KITTI 固定 test 结果属于 v1。其第 60 轮 CT 和原始 SeqTrack3D 方法＋本地 KITTI 适配分别取得 S/P 69.7712/81.9497 和 37.6767/48.2966。[v1 固定测试与官方比较器](../artifacts/ct_checks/20261117_kitti_final_research_review/REPORT.md)

服务器配对测速的命令、计时边界和结果字段见 [V41 训练测速](V41_TRAINING_PERF.md)。

## q0 车宽与高度定位 A/B

A 使用原 Full 的 `uniform`。B 的 `inverse_lwh` 对首框长、宽、高取倒数，再除以三个倒数的均值。在已有锚点车体轴内，先计算逐轴米制 Smooth L1（β = 1 m），再逐轴乘权重、取均值，并沿用中心系数 2。该选项控制主训练 q0 的直接中心监督和相应日志。权重与配方一起写入 manifest。默认 Full 仍为 A。

已有正式运行由两份 manifest 和训练日志标识。检查现有进度时可按快照中的 `server_run_root` 与两个 `run_id` 定位原目录。两组取得第 58–60 轮完整产物后，将各自的运行目录传给 `tools/compare_v41_q0.py`。[现有运行身份](../artifacts/ct_checks/20261118_v41_live_speed_1814/measurements.json)

以下命令用于在匹配的 v3 工作树中独立复现。可选的 `python tools/verify_ct_v41.py verify --resolved` 读取运行源码和依赖摘要。KITTI、CUDA 与 FA2 环境下的主辅训练步骤可按下例检查，两个报告的 `v41_q0_center_weighting` 应分别为 `uniform` 和 `inverse_lwh`。

```bash
(
set -e
PY=/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python
for cfg in 41_full_kitti 41_full_kitti_q0_inverse_lwh; do
  "$PY" tools/check_v41_server.py --cfg "cfgs/ct_seqtrack/$cfg.yaml" \
    --path /home/lishengjie/data/cxtrack/training --devices 0 --steps 2
done
)
```

下面的串行示例会为一次独立复现创建新目录，并从随机初始化训练两个 Full。两组共用 dev、固定轮次、seed42、batch 16、60 轮及主辅采样预算。现有正式运行采用同卡并行，轮次结果由各自的原目录读取。

```bash
(
set -e
PY=/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=42
mkdir -p output
pair_dir=$(mktemp -d output/v41-q0-dev-XXXXXXXX)
dev_args=(--eval_split dev --check_val_every_n_epoch 1 --report_checkpoint last
          --report_last_k 3 --diagnostics_level summary --full_diagnostic_epochs 58 59 60)
"$PY" -u main.py --cfg cfgs/ct_seqtrack/41_full_kitti.yaml \
  --tag v41_q0_uniform --log_dir "$pair_dir/uniform" "${dev_args[@]}"
"$PY" -u main.py --cfg cfgs/ct_seqtrack/41_full_kitti_q0_inverse_lwh.yaml \
  --tag v41_q0_inverse_lwh --log_dir "$pair_dir/inverse_lwh" "${dev_args[@]}"
"$PY" tools/compare_v41_q0.py "$pair_dir/uniform" "$pair_dir/inverse_lwh"
)
```

比较器逐轮核对初始化、数据和源码身份、采样计划及实际 Adam 步数，按场景、轨迹和物理帧配对。两侧均取得至少 10 个目标点且有真实 q0 的预测帧进入三轴 MAE（厘米）。评估采用 GT 车身轴，报告两臂各自达标帧数及交集数。整体 Success/Precision 用选中框并计入首帧。总长至少 100 帧的开发轨迹另列逐轨 S/P、失跟次数和超过 10 m 的预测帧数。

以第 58–60 轮算术均值决定是否值得用独立 seed 复核 B，第 60 轮单列。六个条件是宽向和高度 MAE 各自下降、整体 Success 上升、整体 Precision 持平或上升、长轨等权 Success 持平或上升，以及长轨超过 10 m 的帧数持平或下降。比较器从运行产物读取配置，并核对两组首次训练及各次续训记录的 PyTorch、Lightning、FA2、GPU 型号和计算精度。环境信息缺失或有差异时，报告保留指标和各条件的结果，同时标出归因限制。

## 配置与身份

优先级为 **显式具名 CLI > YAML > 默认值**；未传的 CLI 不覆盖 YAML。没有 `--set`、参数别名或新增调度器。可调整 epoch、batch、seed、workers、LR、weight decay、已有调度、缓存预算和执行/日志频率，不必预先登记每种配方。各项 CLI 受当前配方、可信更新规则与 KITTI 几何约束；正式 run 仍为 Full、scratch、单卡和实际 FA2。

默认值由 `models/ct_v41/config.py` 定义，所选 YAML 可覆盖：

| 项目 | 默认值 |
|---|---|
| 训练 | `epoch=60`、`batch_size=16`、`workers=4`、`seed=42` |
| 优化 | `lr=0.00015`、`wd=0`、`lr_schedule=multistep`、`lr_milestones=[20,40]`、`lr_decay_rate=0.2`、`lr_warmup_steps=0` |
| CPU 点云缓存 | `ct_pointcloud_cache_bytes=268435456` |
| Adam 张量更新 | `v41_adam_foreach=true`，训练使用同一 Adam 的 foreach 后端 |
| FA2 输出回填 | `v41_eval_fa2_restore=true`，无梯度推理时在回填有效槽的同一次写入中将 BF16 转为 FP32 |
| 控制台 | `console_mode=auto`、`progress_refresh_seconds=1`、`plain_log_interval_seconds=30` |
| 标量/诊断 | `log_every_n_steps=50`、`diagnostics_level=summary`、`full_diagnostic_epochs=[]` |
| 可选日志 | `tensorboard=false`、`v41_memory_logging=false` |
| 评估/保存 | `eval_split=test`、`check_val_every_n_epoch=1`、`checkpoint_every_n_epochs=1` |
| 报告选择 | `report_checkpoint=best_precision`、`report_last_k=3` |

直接使用原 v41 命令即可开启这两项。可分别追加 `--no-v41_adam_foreach` 或 `--no-v41_eval_fa2_restore` 回到逐张量 Adam 或先转换再回填的 FA2 路径。YAML 也可将对应键设为 `false`。解析结果写入 `resolved_config.yaml`，启动清单的 `execution_options` 记录请求的开关。FA2 快路要求符合条件的 CUDA/Triton 环境及 decoder 生成的唯一槽索引，训练反传沿用原路径。历史正式 checkpoint 仍按其原运行源码恢复。

调度器仍只有 `step`、`multistep`、`piecewise`。从含 milestones 的 YAML 切换到 step 时，显式传空列表：`--lr_schedule step --lr_milestones`。布尔开关采用 `--tensorboard` / `--no-tensorboard`、`--v41_memory_logging` / `--no-v41_memory_logging`；列表可用 `--full_diagnostic_epochs 1 10 40`，空列表用单独的 `--full_diagnostic_epochs`。旧 `v41_diagnostics`、`v35_train_diagnostics` 保留读取兼容，新诊断档位优先；旧 `v31_evaluate_late3` / `--no_late3` 不再触发训练后的自动 late3 复测。

运行自动保存 `resolved_config.yaml`、`run_manifest.json`，记录实际配方、命令、源码/数据身份及评估政策；无需 `41_registration.json` 或 baseline receipt。启动器 `tools/launch_ct_v41.py --arm full` 只打印命令，按实际 tag、seed、epoch、batch 命名并仅转发显式覆盖项；兄弟 baseline 配方保持原状。

v4 只接受执行身份和源码匹配的 checkpoint。训练续跑必须使用原目录、run_id、源码、训练配置/数据及完整主辅双流 epoch；不把改 LR、epoch、seed 的新配方当作续训。纯显示/诊断项不参与训练配置摘要；独立 `--test` 可改 `eval_split` 与诊断档位，但必须使用新的空输出目录。训练恢复继续核对原评估/选择政策。

v1 固定两组对照使用与各自 manifest 匹配的冻结源码。CT 的源码为 `5c92b1c`，exec v2 的源码基点为 `25345a5`。11 月 16 日变更前的源码保存在 [source_before](../artifacts/ct_checks/v41_run_workflow_20261116-c1065b45/source_before/)。

## 输出与结果含义

`console_mode=auto` 在交互终端使用单行进度条，重定向/nohup 使用 plain；也可明确选 `bar` 或 `plain`。每轮结束输出三行，以下仅为格式示意，尖括号不是已测数值：

```text
E<轮>/<总轮>  Loss: opt=<优化目标> | main_stream=<主流loss> | aux_stream=<辅助流loss>
Test S=<Success> P=<Precision> | lost=<失跟段数> recovered=<恢复段数> | >10m=<帧数>/<预测帧数>
Time train=<时长> eval=<时长> save=<时长> | ckpt=<轮号> | remaining=~<预计剩余>
```

| 文件 | 内容 |
|---|---|
| `<run>/metrics.csv` | 一份追加式长表：`session_id,epoch,step,metric,value`。恢复追加并换 session_id，不重写全历史；新指标直接加行。step 与 epoch loss 使用原指标名区分，稀疏辅助 loss 只作 epoch 汇总。 |
| `epochs/epoch=NNN.json` | 该轮实际记录的全部 epoch loss、评估摘要、计时与 checkpoint 路径；full 评估包含详细表。 |
| `frame_streams/<split>/<session>/epoch=NNN.jsonl` | 每次评估的唯一逐帧流，summary 保留计算/复核指标所需字段，full 增加诊断；恢复不会覆盖旧 session 文件。 |
| `training_audits/epoch=NNN.json` | 既有主辅采样/端点/更新预算与完整性审计。full 训练分组诊断仍写既有 `training_diagnostics/epochNNN.json`。 |
| `formal_checkpoints/epoch=NNN.ckpt` | 默认每轮保存一份完整训练 checkpoint，暂不清理历史。改变保存间隔时仍保存新 best 和最后一轮。 |
| `results.json` | 训练 run 持续记录 `best`、`last`、`main`、`lateK` 与 checkpoint 路径；独立评估目录记录该 checkpoint 的单次评估结果。 |

没有新增 `metrics.jsonl`。TensorBoard 仅在显式开启时写入 `tensorboard/`。`summary` 跳过昂贵详细诊断，`full` 或 `full_diagnostic_epochs` 指定轮启用详细诊断；必要指标与逐帧证据两档都保留。

默认每个完整训练轮都评估 test19–20；间隔可调，但最后一轮始终评估。`best_precision` 按 Precision 严格改善选轮，同分保留较早轮；`last` 选择最后完成轮。`main` 指向选定报告，`lateK` 是**最近 K 个已评估轮**的均值，并记录实际轮号和数量；不足 K 轮时 `complete=false`。这与 v1 固定58/59/60不同。默认 best 是 **在 test 上选轮的结果**，不能写成未参与选择的独立测试结论，也不能与旧 final60/late3 混用。

评估使用 `isolated_split_seed_v2`，按公开 split 固定种子并在结束/异常时还原训练 RNG、loader generator 与各层 train/eval 状态；dev 对应内部 val loader。该隔离机制已实现，运行一致性仍待验收。

## 独立复现、整轮核验与恢复

在匹配的 v3 源码和独立环境中复核实现时，可使用下列针对性测试与真实 batch 检查。

```bash
# 在上传后的 V41 v3 项目根目录运行。
PY=/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python
$PY -m pytest -q tests/test_ct_v41_run_config.py tests/test_launch_ct_v41_config.py tests/test_ct_v41_monitoring.py tests/test_ct_v41_summary.py tests/test_ct_v41_protocol.py tests/test_ct_v41_training.py tests/test_ct_v41_recovery.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=42 \
  PYTORCH_CUDA_ALLOC_CONF=backend:native,roundup_power2_divisions:2 \
  $PY tools/check_v41_server.py --path /home/lishengjie/data/cxtrack/training --devices 0 --steps 2
```

还需以工程 run 验证完整主辅 epoch、实际 Lightning 回调顺序、评估 RNG 隔离、完整 checkpoint/恢复、CSV 追加、summary/full 同权重指标与逐帧覆盖。两 batch smoke 不替代这些验收；工程权重不用于正式初始化。

新 run 示例（40轮/seed7/bs8 为参数覆盖示例，不是性能建议或已运行实验；命令会启动训练）：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=7 \
  $PY -u main.py --cfg cfgs/ct_seqtrack/41_full_kitti.yaml \
  --path /home/lishengjie/data/cxtrack/training --devices 0 \
  --tag v41_v3_e40_s7 --epoch 40 --batch_size 8 --seed 7 \
  --lr 0.0001 --lr_milestones 20 30 --diagnostics_level summary
```

同 run 恢复使用已保存的实际配置；将 `RUN` 和 checkpoint 轮号替换为目标 v3 run，不改配方：

```bash
RUN=/absolute/path/to/the/v3/run
$PY -u main.py --cfg "$RUN/resolved_config.yaml" --log_dir "$RUN" \
  --checkpoint "$RUN/formal_checkpoints/epoch=020.ckpt" --devices 0
```

独立 dev17–18 诊断使用同一 v3 checkpoint，写到新的空目录，不进入训练 run 的 best/lateK：

```bash
EVAL="$(mktemp -d artifacts/ct_checks/v41-v3-dev-XXXXXX)"
$PY -u main.py --cfg "$RUN/resolved_config.yaml" \
  --checkpoint "$RUN/formal_checkpoints/epoch=020.ckpt" --devices 0 \
  --test --eval_split dev --diagnostics_level full --log_dir "$EVAL"
```

旧两组操作与结果约束保留在 [v1 操作记录](CTSEQTRACK_V41_LAUNCH.md)。`tools/compare_ct_v41.py` 仍服务该固定两组历史协议，不是任意 v3 配方的验收器。
