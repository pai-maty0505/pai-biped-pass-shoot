#!/bin/bash
# パスとシュートの場面を、場面とその左右反転の組で試す（足の組が同じ数・同じ難しさになる）。並べて動かす
# 使い方：scripts/eval_pass.sh <方策の名前> <重みのファイル> <出力のフォルダ> <場面の数> <種...>（PASS_ARGS=--ideal で理想的な横パスの試し）
cd "$(dirname "$0")/.."
# メモリが足りなくなって画面ごと落ちないように（biped-kicker issue #12）：2 台の場面は 1 本で約 4 GB（目を 2K にしてから。
# それまでは約 2.9 GB）。並べる数は、学習（GPU）が動いている時は 2 本、ほかは 5 本まで。全体をメモリの上限つきの枠（systemd-run）の中で動かす
if [ -z "$EVAL_SCOPED" ]; then
  if pgrep -f "[t]rain.py" > /dev/null; then maxjobs=${MAXJOBS:-2}; else maxjobs=${MAXJOBS:-5}; fi
  exec systemd-run --user --scope --quiet -p MemoryMax=$((maxjobs * 45 / 10 + 1))G \
    env EVAL_SCOPED=1 MAXJOBS=$maxjobs "$(realpath "$0")" "$@"
fi
maxjobs=${MAXJOBS:-3}
slot() { while [ "$(jobs -rp | wc -l)" -ge "$maxjobs" ]; do wait -n; done; }
name=$1; params=$2; out=$3; n=$4; shift 4
mkdir -p "$out"
for s in "$@"; do
  slot; .venv/bin/python scripts/pass_play.py $PASS_ARGS --name "$name" --params "$params" --random "$n" --seed "$s" --out "$out/orig" > "$out/log_orig_s${s}.log" 2>&1 &
  slot; .venv/bin/python scripts/pass_play.py $PASS_ARGS --name "$name" --params "$params" --random "$n" --seed "$s" --mirror_scene --phase0 0.5 --out "$out/mirror" > "$out/log_mirror_s${s}.log" 2>&1 &
done
wait
.venv/bin/python - "$out" <<'PY'
import json, sys, glob, collections
out = sys.argv[1]
tot = collections.Counter(); n = collections.Counter(); why = collections.Counter()
for f in glob.glob(f"{out}/*/results_s*.json"):
    for r in json.load(open(f))["results"]:
        k = f"出し手{'左' if r['p_side'] == 'left' else '右'}・受け手{'左' if r['r_side'] == 'left' else '右'}"
        n[k] += 1; tot[k] += r["ok"]
        for c, v in r["checks"].items():
            if not v:
                why[c] += 1
print(json.dumps({k: f"{tot[k]}/{n[k]}" for k in sorted(n)}, ensure_ascii=False), dict(why))
PY
