#!/usr/bin/env bash
# 每张卡串行评估完整 Test；两队交叉权重和方案。失败立即停止本队。
set -eu
cd "$(dirname "$0")"
run() {
    local epoch=$1 arm=$2
    shift 2
    bash launch.sh --epoch "$epoch" --out "../results/e${epoch}_${arm}" "$@" >"logs/e${epoch}_${arm}" 2>&1
}
case "$1" in
0) run 58 n2 --n 2; run 59 fg70 --fg .7; run 60 t60 --t .6; run 59 n2 --n 2; run 58 fg70 --fg .7 ;;
1) run 58 t60 --t .6; run 60 fg70 --fg .7; run 59 t60 --t .6; run 60 n2 --n 2 ;;
*) exit 2 ;;
esac

