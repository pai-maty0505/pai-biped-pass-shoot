#!/bin/bash
# 表の試しを、メモリの見張りつきで動かす（11/06。12 本同時で PC のメモリが尽きたので）
# 使い方：out/guarded_grid.sh <設定の組> <出力> <種ごとの場面の数> <種...>　空きが 4 GB を切ったら試しだけを止める
cd "$(dirname "$0")/.."
setsid scripts/eval_grid.sh "$@" > "$2.grid.log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$a" -lt 4000 ]; then echo "メモリの空き ${a} MB：試しを止めた"; kill -- -$pid; exit 1; fi
  sleep 5
done
echo 終わり
