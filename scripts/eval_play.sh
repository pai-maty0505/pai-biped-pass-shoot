#!/bin/bash
# 本番の場面を、場面とその左右反転の両方で、両方の足で試す（左右の当たり外れを消すため）。並べて動かす
# 使い方：scripts/eval_play.sh <方策の名前> <重みのファイル> <出力のフォルダ> <場面の数> <種...>
cd "$(dirname "$0")/.."
# メモリが足りなくなって画面ごと落ちないように（issue #12）：並べる数は、学習（GPU）が動いている時は 4 本、ほかは 8 本まで
# （1 本で約 2.4 GB）。全体を、メモリの上限つきの枠（systemd-run）の中で動かし、足りなければこの評価だけが止まるようにする
if [ -z "$EVAL_SCOPED" ]; then
  if pgrep -f "[t]rain.py" > /dev/null; then maxjobs=${MAXJOBS:-4}; else maxjobs=${MAXJOBS:-8}; fi
  exec systemd-run --user --scope --quiet -p MemoryMax=$((maxjobs * 26 / 10 + 1))G \
    env EVAL_SCOPED=1 MAXJOBS=$maxjobs "$(realpath "$0")" "$@"
fi
maxjobs=${MAXJOBS:-4}
slot() { while [ "$(jobs -rp | wc -l)" -ge "$maxjobs" ]; do wait -n; done; }
name=$1; params=$2; out=$3; n=$4; shift 4
mkdir -p "$out"
for s in "$@"; do
  for k in left right; do
    slot; .venv/bin/python scripts/play.py --name "$name" --params "$params" --kick $k --random "$n" --seed "$s" --out "$out/orig" > "$out/log_orig_s${s}_${k}.log" 2>&1 &
    slot; .venv/bin/python scripts/play.py --name "$name" --params "$params" --kick $k --random "$n" --seed "$s" --mirror_scene --phase0 0.5 --out "$out/mirror" > "$out/log_mirror_s${s}_${k}.log" 2>&1 &
  done
done
wait
.venv/bin/python - "$out" <<'PY'
import json, sys, glob, collections
out = sys.argv[1]
tot = collections.Counter(); n = collections.Counter(); fails = collections.Counter()
for f in glob.glob(f"{out}/*/results_s*_*.json"):
    k = "left" if f.endswith("_left.json") else "right"
    for r in json.load(open(f))["results"]:
        n[k] += 1; tot[k] += r["ok"]
        for c, v in (r.get("checks") or {"none": False}).items():
            if not v: fails[(k, c)] += 1
print(json.dumps({k: f"{tot[k]}/{n[k]}" for k in ("left", "right")}), dict(fails))
PY
