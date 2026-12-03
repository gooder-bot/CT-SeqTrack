#!/usr/bin/env bash
# 从服务器 CT-SeqTrack 根目录运行。使用调用者指定的新目录及物理 GPU。
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?set the physical A40 index}"
OUT=${1:?pass a new results directory}
PY=${PYTHON:-/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python}
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "$OUT"

eval_arm() {
    "$PY" -u -m experiments.geometry_tokens.evaluate "$@"
}

eval_arm --arm A0 --mode closed --scope eight --out "$OUT/eval/A0" --snapshots "$OUT/paired"
eval_arm --arm A0 --mode closed --scope eight --out "$OUT/audit/denseA0" --stride 1 --snapshots "$OUT/paired_all"
eval_arm --arm A0 --mode paired --scope eight --out "$OUT/a0_readback" --snapshots "$OUT/paired"
cmp "$OUT/eval/A0/paired_frames.csv" "$OUT/a0_readback/paired_frames.csv"
"$PY" -m experiments.geometry_tokens.panel --baseline "$OUT/audit/denseA0" --snapshots "$OUT/paired_all" --out "$OUT/audit/coverage"
"$PY" -m experiments.geometry_tokens.projection_check --snapshot "$OUT/paired/00008.pt" \
    --checkpoint output/20261128-v41-support-center-kitti-lr1e-4-step20-gamma01-gpu1-round2/formal_checkpoints/epoch=058.ckpt \
    --out "$OUT/projection_check.json"
for arm in A2 A3 A4; do
    eval_arm --arm "$arm" --mode paired --scope eight --out "$OUT/audit/init/$arm" --snapshots "$OUT/paired_all"
done
for arm in A1 A2 A3 A4; do
    "$PY" -u -m experiments.geometry_tokens.train --arm "$arm" --batch-size 8 --workers 2 \
        --lr 1e-5 --seed 42 --save-steps 200 800 --out "$OUT/$arm"
    eval_arm --arm "$arm" --scope eight --mode both --weights "$OUT/$arm/step200.pt" \
        --out "$OUT/eval/200/$arm" --snapshots "$OUT/paired"
    eval_arm --arm "$arm" --scope eight --mode both --weights "$OUT/$arm/step800.pt" \
        --out "$OUT/eval/800/$arm" --snapshots "$OUT/paired_all"
done
eval_arm --arm A0 --scope full --mode closed --out "$OUT/eval/full/A0"
for arm in A1 A2; do
    eval_arm --arm "$arm" --weights "$OUT/$arm/step800.pt" --scope full --mode closed --out "$OUT/eval/full/$arm"
done
weights=("A1=$OUT/A1/step800.pt" "A2=$OUT/A2/step800.pt" "A3=$OUT/A3/step800.pt" "A4=$OUT/A4/step800.pt")
"$PY" -u -m experiments.geometry_tokens.timing --out "$OUT/timing800" --weights "${weights[@]}"
if [[ -n "${REPLICATE_GPU:-}" ]]; then
    CUDA_VISIBLE_DEVICES="$REPLICATE_GPU" "$PY" -u -m experiments.geometry_tokens.timing \
        --out "$OUT/timing800_gpu$REPLICATE_GPU" --weights "${weights[@]}"
fi
"$PY" -m experiments.geometry_tokens.summarize --root "$OUT" --out "$OUT/analysis"
"$PY" -m experiments.geometry_tokens.readout --root "$OUT/analysis" --out "$OUT/MEASUREMENTS.md"
"$PY" -m experiments.geometry_tokens.evidence_strata --root "$OUT" --out "$OUT/evidence_strata.csv"
"$PY" -m experiments.geometry_tokens.schedule_check --root "$OUT" --out "$OUT/schedule_check.csv"
"$PY" -m experiments.geometry_tokens.plot_tracks --root "$OUT" --out "$OUT/eight_tracks.png"
