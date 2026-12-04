#!/bin/bash
# シュートの場面を、場面とその左右反転の組で試す（蹴る足はボールの来る向きで選ぶので、左右の足が同じ数・同じ難しさになる）。並べて動かす
# 使い方：scripts/eval_shoot.sh <方策の名前> <重みのファイル> <出力のフォルダ> <場面の数> <種...>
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
  slot; .venv/bin/python scripts/shoot.py --name "$name" --params "$params" --random "$n" --seed "$s" --out "$out/orig" > "$out/log_orig_s${s}.log" 2>&1 &
  slot; .venv/bin/python scripts/shoot.py --name "$name" --params "$params" --random "$n" --seed "$s" --mirror_scene --phase0 0.5 --out "$out/mirror" > "$out/log_mirror_s${s}.log" 2>&1 &
done
wait
.venv/bin/python - "$out" <<'PY'
import json, sys, glob, collections
out = sys.argv[1]
tot = collections.Counter(); n = collections.Counter(); why = collections.Counter()
for f in glob.glob(f"{out}/*/results_s*_*.json"):
    for r in json.load(open(f))["results"]:
        k = r["side"]; n[k] += 1; tot[k] += r["ok"]
        if r["ok"]:
            continue
        if r.get("commit_t") is None:
            why[(k, "予定なし")] += 1
        elif r.get("touched") is None:
            why[(k, "当たらない")] += 1
        else:
            for c, v in r["checks"].items():
                if not v:
                    why[(k, c)] += 1
print(json.dumps({k: f"{tot[k]}/{n[k]}" for k in ("left", "right")}), dict(why))
PY
