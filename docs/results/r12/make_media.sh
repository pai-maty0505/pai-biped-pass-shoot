#!/bin/bash
# 新 issue（受け手が斜めに走って寄る・r12_run30）の 8 本（11/06）
cd "$(dirname "$0")/../../.."
run() { n=$1; cell=$2; seed=$3; only=$4; mir=$5; title=$6
  .venv/bin/python scripts/make_media.py --preset scripts/presets/r12_run30.env --cell $cell --random 4 --seed $seed --only $only $mir \
    --name $n --title "$title" --media docs/media/r12 --results docs/results/r12/media > out/r12_$n.log 2>&1; echo "$n $(grep 結果： out/r12_$n.log)"; }
run ok_lat_mid_R lat:mid 2 3 "" "成功：横パス・中（5.7 m）出し手が左から" &
run ok_lat_near_L lat:near 2 3 --mirror "成功：横パス・近い（3.9 m）出し手が右から" &
run ok_diag_far_R diag:far 2 0 "" "成功：斜め前・遠い（8.1 m）出し手が左から" &
run ok_lat_far_L lat:far 1 2 --mirror "成功：横パス・遠い（8.5 m）出し手が右から" &
wait
run ng_lat_far_behind lat:far 1 1 "" "失敗：横パス・遠い（7.8 m）ボールが受け手の後ろを抜ける" &
run ng_lat_near_miss lat:near 1 3 "" "失敗：横パス・近い（3.5 m）シュートが外れる" &
run ng_diag_far_slowball diag:far 2 2 "" "失敗：斜め前・遠い（7.6 m）蹴る時のボールが遅い" &
run ng_lat_near_overrun lat:near 1 1 --mirror "失敗：横パス・近い（5.4 m）パスが弱く、受け手が追い越す" &
wait
