#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/repo"
cd repo
exec /home/lishengjie/miniconda3/envs/ctseqtrack3d/bin/python -u ../run.py "$@"

