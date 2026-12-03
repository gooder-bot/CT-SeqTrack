#!/usr/bin/env bash
# 第二次训练使用自己的 settings、checkpoint 和缓冲。原生扫描完成后启动。
set -eu
cd "$(dirname "$0")"
test -f results/k58_native/score.json
run() {
    local arm=$1
    shift
    bash launch.sh --donor k0 --epoch 58 --out "../results/k58_${arm}" "$@" >"logs/k58_${arm}" 2>&1
}
case "$1" in
0) run n2 --n 2; run fg70 --fg .7 ;;
1) run t60 --t .6 ;;
*) exit 2 ;;
esac

