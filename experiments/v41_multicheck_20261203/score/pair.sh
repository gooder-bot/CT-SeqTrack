#!/usr/bin/env bash
# 从隔离 repo 根执行，父目录的 results/train 读短窗权重，results/score 写完整 Test。
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?select one physical GPU before running}"
: "${1:?supply donor name}"
P=${CT_PYTHON:-/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
cd "$root"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1
source_results=${TRAIN_RESULTS:-../results/train}
dest=${SCORE_RESULTS:-../results/score}
donor=$1
for arm in original foreach; do
    folder="$dest/$donor/$arm"
    mkdir -p "$dest/$donor"
    "$P" -B "$here/score_window.py" "$source_results/$donor/$arm/updated.pt" "$folder" > "$dest/$donor/$arm.log" 2>&1
done
"$P" "$here/compare.py" "$dest/$donor/original" "$dest/$donor/foreach" --out "$dest/$donor/pair.json"
