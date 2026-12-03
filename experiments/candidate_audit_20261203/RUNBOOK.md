# 在 A40 服务器重现实验

已执行目录为 `/home/lishengjie/study/lcyu/experiments/candidate_audit_20261203`。本地交付目录的 `results/` 包含同名结果，20 份帧流均与服务器 SHA-256 相符。主仓 commit 为 `7e4c514e6830d8903d19d262540c3da648d9822e`。以下命令在服务器 bash 执行，使用独立输出路径。

```bash
cd /home/lishengjie/study/lcyu/CT-SeqTrack
BASE=$PWD
SRC=$BASE/../experiments/candidate_audit_20261203
NEW=$(mktemp -d "$BASE/../experiments/candidate-repro-XXXXXXXX")
mkdir "$NEW/repo" "$NEW/results" "$NEW/logs"
git archive 7e4c514 main.py requirement.txt models utils datasets tools cfgs tests | tar -x -C "$NEW/repo"
cp "$SRC"/{install_policy.py,policy.py,run.py,launch.sh,full_queue.sh,k0_queue.sh,panel_check.py,verify_pairing.py,validate_runs.py,recovery_crop.py} "$NEW/"
cd "$NEW"
python3 install_policy.py repo "$BASE" > source_patch_hashes.txt
```

**输入。** 运行器读取原始归档 settings，严格加载模型参数、局部岭门和 Support-Center 缓冲，验证 checkpoint SHA-256、KITTI 输入和 Test OXTS 身份。沿用服务器 `ctseqtrack3d` 环境和 A40。数据根为 `/home/lishengjie/data/cxtrack/training`。round2 用 `round2_C_p1_q32/settings.json`，替换同 run 的轮次和 checkpoint 文件；K0 训练的 E58 使用本 run 独立 Q32 归档的 resolved YAML 和自己的 checkpoint。运行时 `setup.json` 同时保存解析配置及独立实验策略参数 `args`。YAML 中的固定参数仍对应训练配方，实际冻结推理使用隔离副本的 [policy.py](policy.py)。[四个模型的身份与原生分数](native_summary.csv)

**八轨核验。** 每条轨均从给定首框开始，同一批内按轨长退出。使用相同八轨面板（817 个预测步）检查首次分叉。

```bash
export CUDA_VISIBLE_DEVICES=0
bash launch.sh --epoch 58 --scope panel --out ../results/p58_native
bash launch.sh --epoch 58 --scope panel --n 2 --out ../results/p58_n2
bash launch.sh --epoch 58 --scope panel --t .6 --out ../results/p58_t60
bash launch.sh --epoch 58 --scope panel --fg .7 --out ../results/p58_fg70
python3 panel_check.py results --out panel.json
```

**完整 KITTI Car Test。** 每次完整运行 6,304 个预测步，另计 120 个合法首框。调度来自 `host.test_dataloader()`，原生 `_forward_raw → BatchBuilder.commit → evaluation.add_batch`。取数、B0/B1/局部票/B3 前向、K0 和提交均在线执行，所有新增的真值归因均在提交后执行。随运行的相对输出路径以隔离副本 `repo/` 为基准。

```bash
for ep in 58 59 60; do
    bash launch.sh --epoch "$ep" --out "../results/e${ep}_native"
done
bash launch.sh --donor k0 --epoch 58 --out ../results/k58_native
python3 verify_pairing.py results --out pairing.json

# 两个终端可分别执行队列 0、1。以下顺序执行同样得到完整配对。
CUDA_VISIBLE_DEVICES=0 bash full_queue.sh 0
CUDA_VISIBLE_DEVICES=1 bash full_queue.sh 1
CUDA_VISIBLE_DEVICES=0 bash k0_queue.sh 0
CUDA_VISIBLE_DEVICES=1 bash k0_queue.sh 1
python3 validate_runs.py results --out validated.json

PY=/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python
PYTHONPATH="$PWD/repo" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$PY" recovery_crop.py results --out recovery
PYTHONPATH="$PWD/repo" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$PY" recovery_crop.py results --runs k58_native --out recovery_k58
```

**逐帧与表格。** 每个 `results/<权重>_<策略>/` 均有 `setup.json`、`score.json` 和 `frames.jsonl.gz`。以 e58_t60 为例，`diagnostic_candidates` 保存四槽几何、实际积分、支持 ID 和目标计数、rival_index、预测/真实收益；`audit` 保存四槽 S/P/T、18 维门特征、票簇 ID、三个前景阈值的分槽支持来源、实际点 ID 哈希、可信位置与速度及传感器坐标下的目标速度；`k0_odometry`、`trusted_write`、`diagnostic_search_*` 保存改选、提交和裁剪。首框单列。预测 S/P/T 均为 sigmoid 输出。支持来源列按本车、其他标注 Car 和剩余点离线归因。每个轨迹内 scan 唯一，跨轨请按 scene、track、scan 联结。文件哈希和原生门决策区间在 [逐流验证](validated.json)。

在本地项目根目录，设 `A=experiments/candidate_audit_20261203`。以下 bash 命令使用上述结果重算。回放的 OXTS/点 ID 归因输入和命令见 [重放说明](replay/README.md)。

```bash
A=experiments/candidate_audit_20261203
python "$A/analyze_closed.py" "$A/results" --out "$A/closed"
python "$A/analyze_closed.py" "$A/results" --prefix k --epoch 58 --out "$A/closed"
python "$A/analyze_closed.py" "$A/results" --prefix p --epoch 58 --out "$A/closed"
python "$A/make_tables.py"
python "$A/evidence.py"
python "$A/evidence.py" --native k58_native --out "$A/evidence_k58"
python "$A/strata.py" "$A/results" --out "$A/recomputed_strata.csv"
```

隔离源码原值与 E58、E59 原生归档以及 K0 训练 E58 同期归档逐字段相同。[Round2 对账](pairing.json) · [K0 对账](k58_pairing.json) · [选框、K0、几何、历史及 Support-Center 合同测试](contract_tests)

