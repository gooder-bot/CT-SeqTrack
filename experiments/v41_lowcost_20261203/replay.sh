#!/usr/bin/env bash
# 在本次隔离 repo 或同提交且含本实验目录的仓库中运行。OUT 必须是全新目录。
set -euo pipefail
if [[ $# != 2 ]]; then
    echo 'Usage: OUT=/new/dir [CUDA_VISIBLE_DEVICES=0] bash replay.sh original|folded|scatter|both stream|panel|full' >&2
    exit 2
fi
: "${OUT:?set OUT to a new output directory}"
: "${CUDA_VISIBLE_DEVICES:=0}"
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
output=$(realpath -m "$OUT")
export CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
cd "$root"
python_bin=${CT_PYTHON:-/home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python}
args=(--arm "$1" --scope "$2" --out "$output")
if [[ -n ${SETTINGS:-} ]]; then args+=(--settings "$SETTINGS"); fi
exec "$python_bin" -B -m experiments.v41_lowcost_20261203.closed "${args[@]}"
