#!/usr/bin/env bash
# 在独立 checkout 根目录运行。原 E58 仓库只用于读取权重、manifest 与训练银行。
set -euo pipefail
: "${OUT:?set OUT to a new experiment results directory}"
: "${CUDA_VISIBLE_DEVICES:?select one physical GPU}"
ENVROOT=${ENVROOT:-/home/lishengjie/miniconda3/envs/ctseqtrack3d}
export LD_LIBRARY_PATH="$ENVROOT/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
if [[ -n "$(ls -A "$OUT")" ]]; then
    echo "OUT must be empty: $OUT" >&2
    exit 1
fi
export NUMBA_CACHE_DIR="$OUT/numba" MPLCONFIGDIR="$OUT/mpl"
HERE=$(cd "$(dirname "$0")" && pwd)
PY="$ENVROOT/bin/python"
for mode in original foreach fused; do
    "$PY" -Bu "$HERE/adam_window.py" --arm "$mode" --audit --warm 0 --steps 32 \
        --out "$OUT/audit-$mode" > "$OUT/audit-$mode.log" 2>&1
    if [[ "$mode" == original ]]; then
        "$PY" -Bu "$HERE/fixed_update.py" --results "$OUT" > "$OUT/fixed_update.log" 2>&1
    fi
done
i=0
for mode in original foreach fused fused foreach original; do
    i=$((i+1))
    "$PY" -Bu "$HERE/adam_window.py" --arm "$mode" --out "$OUT/time-$i-$mode" \
        > "$OUT/time-$i-$mode.log" 2>&1
done
"$PY" "$HERE/summarize.py" "$OUT"
