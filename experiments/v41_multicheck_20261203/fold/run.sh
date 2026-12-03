#!/usr/bin/env bash
# 固定四份 donor 的完整 Test，各自保持原来记录的诊断级别与配置。OUT 指全新目录。
set -euo pipefail
: "${OUT:?set OUT to a new results directory}"
: "${CUDA_VISIBLE_DEVICES:?choose one physical GPU}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
P=${CT_PYTHON:-/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python}
HERE=experiments/v41_multicheck_20261203/fold
mkdir "$OUT"
for donor in round2_e59 k0_e52 k0_e58 six_e63; do
    for arm in original folded; do
        "$P" -Bu "$HERE/evaluate.py" --case "$donor" --arm "$arm" --out "$OUT/${donor}_$arm"
    done
    "$P" "$HERE/summarize.py" "$OUT/${donor}_original" "$OUT/${donor}_folded" --out "$OUT/${donor}_comparison.json"
done
"$P" "$HERE/confirm.py" "$OUT"
