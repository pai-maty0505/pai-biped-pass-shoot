#!/bin/bash
# 調整に使っていない種 5・6 の試し（h15、pass12＋recv8・recv5、r17_two）の動画 12 本（11/07）。同時に 4 本まで
cd "$(dirname "$0")/../../.."
mkdir -p out/h15_media
run() { n=$1; cell=$2; seed=$3; only=$4; mir=$5; title=$6
  .venv/bin/python scripts/make_media.py --preset scripts/presets/r17_two.env --cell $cell --random 6 --seed $seed --only $only $mir \
    --name $n --title "$title" --media docs/media/h15 --results docs/results/h15/media > out/h15_media/$n.log 2>&1; echo "$n $(grep -m1 結果： out/h15_media/$n.log)"; }
run ok_back_near_L back:near 6 2 --mirror "成功：斜め後ろから・近い（4.6 m）出し手が右から" &
run ok_back_far_R back:far 5 1 "" "成功：斜め後ろから・遠い（8.6 m）出し手が左から" &
run ok_side_near_L side:near 5 2 --mirror "成功：横から・近い（4.3 m）出し手が右から" &
run ok_side_far_R side:far 6 2 "" "成功：横から・遠い（8.3 m）出し手が左から" &
wait
run ok_front_near_R front:near 5 1 "" "成功：斜め前から・近い（3.8 m）出し手が左から" &
run ok_front_far_L front:far 6 1 --mirror "成功：斜め前から・遠い（8.2 m）出し手が右から" &
run ng_back_near_miss back:near 6 0 --mirror "失敗：斜め後ろから・近い（3.7 m）シュートが外れる" &
run ng_front_far_miss front:far 6 1 "" "失敗：斜め前から・遠い（8.2 m）シュートが外れる" &
wait
run ng_front_near_notouch front:near 6 5 "" "失敗：斜め前から・近い（3.7 m）受け手が当てられない" &
run ng_side_near_stable side:near 5 1 "" "失敗：横から・近い（4.7 m）蹴った後に受け手が傾く" &
run ng_front_near_slow front:near 6 0 "" "失敗：斜め前から・近い（4.4 m）受け手の走りが遅い" &
run ng_front_far_stable front:far 5 2 --mirror "失敗：斜め前から・遠い（8.0 m）蹴った後に出し手が傾く" &
wait
