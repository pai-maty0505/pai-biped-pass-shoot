#!/bin/bash
# 12 種類のパスの出発点（h1、pass9＋recv5、r12_run30）の動画 12 本（11/06）。同時に 4 本まで
cd "$(dirname "$0")/../../.."
mkdir -p out/h1_media
run() { n=$1; cell=$2; seed=$3; only=$4; mir=$5; title=$6
  .venv/bin/python scripts/make_media.py --preset scripts/presets/r12_run30.env --cell $cell --random 6 --seed $seed --only $only $mir \
    --name $n --title "$title" --media docs/media/h1 --results docs/results/h1/media > out/h1_media/$n.log 2>&1; echo "$n $(grep -m1 結果： out/h1_media/$n.log)"; }
run ok_back_near_R back:near 2 2 "" "成功：斜め後ろから・近い（4.2 m）出し手が左から" &
run ok_back_far_L back:far 1 0 --mirror "成功：斜め後ろから・遠い（8.8 m）出し手が右から" &
run ok_side_near_L side:near 2 3 --mirror "成功：横から・近い（4.9 m）出し手が右から" &
run ok_side_far_R side:far 1 1 "" "成功：横から・遠い（8.3 m）出し手が左から" &
wait
run ok_front_near_R front:near 1 3 "" "成功：斜め前から・近い（4.3 m）出し手が左から" &
run ok_front_far_L front:far 1 3 --mirror "成功：斜め前から・遠い（8.2 m）出し手が右から" &
run ng_side_near_a side:near 1 4 "" "失敗C：横から・近い（4.8 m）ボールが受け手の後ろを抜ける" &
run ng_side_near_b side:near 2 1 "" "失敗A：横から・近い（4.5 m）出し手の二度当たりで、受け手が転ぶ" &
wait
run ng_back_near back:near 2 4 "" "失敗B：斜め後ろから・近い（3.6 m）出し手の二度当たりで、走り抜ける" &
run ng_back_far back:far 2 0 --mirror "失敗F：斜め後ろから・遠い（8.1 m）受け手が足を緩める" &
run ng_front_near front:near 1 5 --mirror "失敗D：斜め前から・近い（3.7 m）シュートが外れる" &
run ng_front_far front:far 2 4 "" "失敗E：斜め前から・遠い（8.8 m）シュートが外れる" &
wait
