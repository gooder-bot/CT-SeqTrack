#!/usr/bin/env bash
# 原生 K0 E30 的常规诊断级别。按正反序在指定的一张物理 GPU 上运行。
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?select one physical GPU}"
: "${OUT:?supply a new output directory}"
out=$(realpath -m "$OUT")
mkdir "$out"
base=$(cd "$(dirname "$0")" && pwd)
cd "$base/../.."
envroot=${ENVROOT:-/home/lishengjie/miniconda3/envs/ctseqtrack3d}
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="$out/numba" MPLCONFIGDIR="$out/mpl"
export LD_LIBRARY_PATH="$envroot/lib:${LD_LIBRARY_PATH:-}"
for name in p1_original p1_foreach p2_foreach p2_original; do
    mode=${name#*_}
    "$envroot/bin/python" -Bu "$base/train/window.py" --donor k0_e30 --arm "$mode" --timing-only \
        --steps 50 --out "$out/$name" > "$out/$name.log" 2>&1
done
