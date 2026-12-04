#!/bin/bash
# 学習を裏で動かす。物理計算の警告はログから除く
# 使い方：scripts/rl/run_train.sh <name> <train.py の引数...>
cd "$(dirname "$0")/../.."
name=$1; shift
PY=${PY:-.venv/bin/python}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p logs
"$PY" -u scripts/rl/train.py --name "$name" "$@" 2>&1 \
  | grep --line-buffered -v "iterations limit\|warn_overflow\|nefc overflow\|Module .* load on device" > "logs/train_$name.out"
