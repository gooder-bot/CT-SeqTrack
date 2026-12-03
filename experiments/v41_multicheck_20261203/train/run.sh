#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?set OUT to the results/train directory}"
: "${CUDA_VISIBLE_DEVICES:?select a physical GPU}"
ENVROOT=${ENVROOT:-/home/lishengjie/miniconda3/envs/ctseqtrack3d}
export LD_LIBRARY_PATH="$ENVROOT/lib:${LD_LIBRARY_PATH:-}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
export NUMBA_CACHE_DIR="$OUT/numba" MPLCONFIGDIR="$OUT/mpl"
here=$(cd "$(dirname "$0")" && pwd)
donors=("$@")
if [[ ${#donors[@]} == 0 ]]; then donors=(round2_e58 k0_e10 k0_e30 k0_e52 six_e63); fi
for donor in "${donors[@]}"; do
    mkdir -p "$OUT/$donor"
    order=(original foreach)
    if [[ "$donor" == k0_e10 || "$donor" == k0_e52 ]]; then order=(foreach original); fi
    for arm in "${order[@]}"; do
        if [[ -e "$OUT/$donor/$arm" || -e "$OUT/$donor/$arm.stdout" ]]; then
            echo "Use a new output directory: $OUT/$donor/$arm" >&2
            exit 2
        fi
        "$ENVROOT/bin/python" -Bu "$here/window.py" --arm "$arm" --donor "$donor" --steps 50 \
            --out "$OUT/$donor/$arm" > "$OUT/$donor/$arm.stdout" 2>&1
    done
done
