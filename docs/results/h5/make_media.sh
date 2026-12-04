#!/bin/bash
# 止まって蹴る出し手の 4 回目（h5、pass12＋recv5、r13d_stand）の動画 12 本（11/06）。同時に 4 本まで
cd "$(dirname "$0")/../../.."
mkdir -p out/h5_media
run() { n=$1; cell=$2; seed=$3; only=$4; mir=$5; title=$6
  .venv/bin/python scripts/make_media.py --preset scripts/presets/r13d_stand.env --cell $cell --random 6 --seed $seed --only $only $mir \
    --name $n --title "$title" --media docs/media/h5 --results docs/results/h5/media > out/h5_media/$n.log 2>&1; echo "$n $(grep -m1 結果： out/h5_media/$n.log)"; }
run ok_back_near_R back:near 2 3 "" "成功：斜め後ろから・近い（4.0 m）出し手が左から" &
run ok_back_far_L back:far 2 1 --mirror "成功：斜め後ろから・遠い（9.2 m）出し手が右から" &
run ok_side_far_L side:far 1 3 --mirror "成功：横から・遠い（8.9 m）出し手が右から" &
run ok_front_near_L front:near 1 3 --mirror "成功：斜め前から・近い（4.3 m）出し手が右から" &
wait
run ok_front_far_R front:far 2 0 "" "成功：斜め前から・遠い（7.7 m）出し手が左から" &
run ng_front_near_late front:near 1 5 --mirror "失敗：斜め前から・近い（3.7 m）蹴るのが遅れる" &
run ng_front_near_notouch front:near 2 3 "" "失敗：斜め前から・近い（4.0 m）受け手が当てられない" &
run ng_back_near_miss back:near 2 5 "" "失敗：斜め後ろから・近い（3.5 m）シュートが外れる" &
wait
run ng_side_far_miss side:far 1 3 "" "失敗：横から・遠い（8.9 m）シュートが外れる" &
run ng_side_near_notouch side:near 1 3 --mirror "失敗：横から・近い（3.6 m）受け手が当てられない" &
run ng_front_far_stable front:far 1 3 --mirror "失敗：斜め前から・遠い（8.2 m）蹴った後に出し手が傾く" &
run ok_side_near_R side:near 2 4 "" "成功：横から・近い（3.8 m）出し手が左から" &
wait
