#!/usr/bin/env python3
"""eval_grid.sh の結果を、パスの種類 × 道のり × 出し手の側の表にする（11/06）。

    .venv/bin/python scripts/grid_table.py out/h0

12 種類のパスの表（斜め後ろから・横から・斜め前から × 近い・遠い × 左右）と、前の表（スルーパス・斜め前・横パス × 近い・中・遠い）の
どちらも、フォルダにあるマスだけを並べる。左右は出し手のいる側（左右反転の前の場面は、受け手から見て出し手が左）。
"""
import collections
import glob
import json
import sys
from pathlib import Path

TYPES = [("back", "斜め後ろから"), ("side", "横から"), ("front", "斜め前から"),
         ("thru", "スルーパス"), ("diag", "斜め前"), ("lat", "横パス")]
DISTS = [("near", "近い 3〜5 m"), ("mid", "中 5〜7 m"), ("far", "遠い 7〜10 m")]


def main():
    out = Path(sys.argv[1])
    have = {p.name for p in out.iterdir() if p.is_dir()}
    types = [t for t in TYPES if any(f"{t[0]}_{d}" in have for d, _ in DISTS)]
    dists = [d for d in DISTS if any(f"{t}_{d[0]}" in have for t, _ in types)]
    tot, why = [0, 0], collections.Counter()
    rows = ["| パス | " + " | ".join(d for _, d in dists) + " | 計 |", "|---" * (len(dists) + 2) + "|"]
    for t, tn in types:
        cells, t_ok, t_n = [], 0, 0
        for d, _ in dists:
            side = {}
            for f in glob.glob(str(out / f"{t}_{d}" / "*" / "results_s*.json")):
                for r in json.load(open(f))["results"]:
                    k = "左から" if r["p_side"] == "right" else "右から"   # 出し手が受け手の左にいれば右足で蹴る
                    s_ = side.setdefault(k, [0, 0])
                    s_[0] += r["ok"]; s_[1] += 1
                    for c, v in r["checks"].items():
                        if not v:
                            why[c] += 1
            ok, n = sum(v[0] for v in side.values()), sum(v[1] for v in side.values())
            t_ok += ok; t_n += n
            cells.append(f"{ok}/{n}（" + "・".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(side.items())) + "）" if n else "—")
        tot[0] += t_ok; tot[1] += t_n
        rows.append(f"| {tn} | " + " | ".join(cells) + f" | {t_ok}/{t_n} |")
    print("\n".join(rows))
    print(f"\n全体 {tot[0]}/{tot[1]}（{100 * tot[0] / max(tot[1], 1):.0f} %）  失敗の判定 {dict(why.most_common())}")


if __name__ == "__main__":
    main()
