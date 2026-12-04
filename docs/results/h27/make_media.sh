#!/bin/bash
# カルマンフィルタで走る速さを直す形の動画（11/07）。h27＝種 9・10、r24_dv（12 本）。h24＝種 1・2、パスが出た後は目だけの形 r25_eyes2（3 本）。同時に 4 本まで
cd "$(dirname "$0")/../../.."
mkdir -p out/h27_media
run() { n=$1; p=$2; cell=$3; seed=$4; only=$5; mir=$6; title=$7
  .venv/bin/python scripts/make_media.py --preset scripts/presets/$p.env --cell $cell --random 6 --seed $seed --only $only $mir \
    --name $n --title "$title" --media docs/media/h27 --results docs/results/h27/media > out/h27_media/$n.log 2>&1; echo "$n $(grep -m1 結果： out/h27_media/$n.log)"; }
run ok_back_near_L r24_dv back:near 9 2 --mirror "成功：斜め後ろから・近い（3.6 m）出し手が右から" &
run ok_back_far_R r24_dv back:far 9 2 "" "成功：斜め後ろから・遠い（8.8 m）出し手が左から" &
run ok_side_near_L r24_dv side:near 10 2 --mirror "成功：横から・近い（3.5 m）出し手が右から" &
run ok_side_far_R r24_dv side:far 10 2 "" "成功：横から・遠い（8.4 m）出し手が左から" &
wait
run ok_front_near_R r24_dv front:near 10 2 "" "成功：斜め前から・近い（3.9 m）出し手が左から" &
run ok_front_far_L r24_dv front:far 10 0 --mirror "成功：斜め前から・遠い（9.7 m）出し手が右から" &
run ng_back_near_miss r24_dv back:near 10 2 "" "失敗：斜め後ろから・近い（3.7 m）シュートが外れる" &
run ng_side_far_miss r24_dv side:far 9 3 --mirror "失敗：横から・遠い（9.1 m）シュートが外れる" &
wait
run ng_front_far_miss r24_dv front:far 9 0 --mirror "失敗：斜め前から・遠い（9.5 m）シュートが外れる" &
run ng_front_near_slow r24_dv front:near 9 4 "" "失敗：斜め前から・近い（3.7 m）受け手の走りが遅い" &
run ng_side_far_stable r24_dv side:far 9 5 "" "失敗：横から・遠い（9.1 m）蹴った後に出し手が傾く" &
run ng_back_near_double r24_dv back:near 9 5 "" "失敗：斜め後ろから・近い（3.6 m）出し手が二度当てる" &
wait
run eyes_ok_front_far_L r25_eyes2 front:far 1 3 --mirror "目だけで受ける 成功：斜め前から・遠い（8.2 m）出し手が右から" &
run eyes_ok_side_near_R r25_eyes2 side:near 1 0 "" "目だけで受ける 成功：横から・近い（4.2 m）出し手が左から" &
run eyes_ng_back_near_miss r25_eyes2 back:near 2 0 "" "目だけで受ける 失敗：斜め後ろから・近い（3.6 m）シュートが外れる" &
wait
