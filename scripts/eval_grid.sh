#!/bin/bash
# あらゆるケースの確かめ（11/06）：パスの種類（スルーパス・斜め前・横）× 道のり（近い・中・遠い）× 出し手の側（左・右＝左右反転）。
# 1 マス = 種ごとに n 場面 × 種の数 × 2（場面と左右反転）。設定の組（scripts/presets/*.env）の ARGS と環境変数で動かす。
# 使い方：scripts/eval_grid.sh <設定の組> <出力のフォルダ> <種ごとの場面の数> <種...>
#   例：scripts/eval_grid.sh scripts/presets/r12_run30.env out/h0 6 1 2   （1 マス 24 場面＝左右 12 ずつ、6 マスで 144 場面。11/06）
#   前の表（スルーパス・斜め前・横パス × 近い・中・遠い）は GRID_CELLS="thru:near thru:mid ... lat:far"
#   GRID_CELLS="thru:near lat:far" で一部のマスだけ
cd "$(dirname "$0")/.."
preset=$1; out=$2; n=$3; shift 3
args=""
while IFS='=' read -r k v; do
  case "$k" in ''|\#*) continue ;; ARGS) args=$v ;; *) export "$k=$v" ;; esac
done < "$preset"
# 12 種類のパス（11/06）：back＝斜め後ろから・side＝横から・front＝斜め前から（ボールが前から戻ってくる）× near・far × 左右
# （角はパスの向きと受け手の走る向き＝ゴールの向きの間。thru・diag・lat・mid は前の表）
declare -A ANG=([thru]="10,30" [diag]="30,60" [lat]="60,100" [back]="30,60" [side]="75,105" [front]="110,150")
declare -A S=([thru]="1.0,5.0" [diag]="1.5,8.0" [lat]="2.5,8.0" [back]="1.5,8.0" [side]="2.5,9.0" [front]="1.0,9.0")
declare -A XK=([thru]="-4.0,9.0" [diag]="-2.0,9.0" [lat]="0.0,11.0" [back]="-2.0,9.0" [side]="0.0,13.0" [front]="2.0,20.0")
declare -A D=([near]="3,5" [mid]="5,7" [far]="7,10")
cells=${GRID_CELLS:-"back:near back:far side:near side:far front:near front:far"}
mkdir -p "$out"
cp "$preset" "$out/preset.env"
for cell in $cells; do
  typ=${cell%%:*}; dist=${cell##*:}
  ADAPT_ANG=${ANG[$typ]} ADAPT_S=${S[$typ]} ADAPT_XK=${XK[$typ]} ADAPT_D=${D[$dist]} PASS_ARGS="${args% --name*}" \
    scripts/eval_pass.sh "$(sed -E 's/.*--name ([^ ]+).*/\1/' <<< "$args")" "$(sed -E 's/.*--params ([^ ]+).*/\1/' <<< "$args")" \
    "$out/${typ}_${dist}" "$n" "$@" > "$out/${typ}_${dist}.log" 2>&1
  echo "$typ $dist $(tail -1 "$out/${typ}_${dist}.log")"
done
.venv/bin/python scripts/grid_table.py "$out"
