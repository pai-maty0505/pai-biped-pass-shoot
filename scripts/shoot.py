#!/usr/bin/env python3
"""シュート：ゴールへ向かって走るロボットに、横・斜めから転がってくるボールを、走りながらゴールへ蹴り込む。

  ・ロボットは原点で +x を向いて立ち、すぐに走り出す。ゴール（サッカーの公式の大きさ：幅 7.32 m・高さ 2.44 m）は +x の先で、
    真ん中は y = 0。ゴールキーパーはいない
  ・ボールは、出会う所（前 4〜7 m・横 ±1 m）でちょうど 0.4〜1.2 m/s になるように、横・斜め（+x から 30〜90°）の 7〜9 m 先から転がす
  ・ゴールラインは、出会う所から 4〜10 m 先
  ・走る・蹴る・目で測る・計画は、本番の場面（play.py の run）と同じ。ゴールがある時は、胴の向き（＝蹴る向き）を、
    出会う所からゴールのポストの内側より AIM_MARGIN だけ内を向く範囲に収める
  ・ボールの位置は目で測る。ゴールの位置は分かっている（自分の位置が分かっているとする）
  ・蹴る足は、ボールの来る向きで選ぶ（左から来たら左足、右から来たら右足）。反対側から来る横のボールは、手前の足に先に当たるため
    （issue #11）。場面とその左右反転を組で試すので、左右の足は同じ数・同じ難しさになる

成功の基準は README 1.（シュート）：決めた足で当て、走りながら（当たる前 1 秒 0.8 m/s 以上、ボールは 0.3 m/s 以上で転がっている）、
ボール全体がゴールラインをポストの間・クロスバーの下で越え、蹴った後 2 秒よろけず（傾き・向き 15° 以内）、両足が同時に床に着かない。

    .venv/bin/python scripts/shoot.py --name kick4 --random 12 --seed 1                       # 足は来る向きで選ぶ
    .venv/bin/python scripts/shoot.py --name kick4 --random 12 --seed 1 --mirror_scene --phase0 0.5
    .venv/bin/python scripts/shoot.py --name kick4 --random 12 --seed 1 --only 0 --video
    .venv/bin/python scripts/shoot.py --name kick4 --kick left --random 12 --seed 1           # どの場面も左足で（比べる時）
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import play  # noqa: E402

ROOT = play.ROOT
POLICY = play.pl


def scenario(rng):
    """ランダムな場面：出会う所・ゴールラインの位置・ボールの最初の位置・出会う所での速さ・転がす時刻。"""
    ax, ay = rng.uniform(4.0, 7.0), rng.uniform(-1.0, 1.0)
    gx = ax + rng.uniform(4.0, 10.0)
    while True:
        dist = rng.uniform(7.0, 9.0)
        ang = rng.choice([-1.0, 1.0]) * np.radians(rng.uniform(30.0, 90.0))     # 出会う所から見たボールの最初の位置（+x から）
        b0 = (ax + dist * np.cos(ang), ay + dist * np.sin(ang))
        if b0[0] <= gx - 1.0:                                                   # ゴールラインより手前から転がす
            break
    return dict(b0=b0, aim=(ax, ay), v_end=rng.uniform(0.4, 1.2), t_roll=1.0, goal=dict(x=gx, y=0.0),
                come_deg=float(np.degrees(ang)))


def fixed_scenario(args):
    """ボールの来る向きを決めた場面（issue #15 の動画用）。出会う所は (aim_x, 0)、ボールはそこから dist の所から転がる。"""
    ax, ang = args.aim_x, np.radians(args.angle)
    b0 = (ax + args.dist * np.cos(ang), args.dist * np.sin(ang))
    gx = ax + args.shot
    assert b0[0] <= gx - 1.0, "ボールの転がり始めがゴールラインに近すぎる（--shot を大きく）"
    return dict(b0=b0, aim=(ax, 0.0), v_end=args.v_end, t_roll=1.0, goal=dict(x=gx, y=0.0), come_deg=float(args.angle))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="kick4")
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--kick", default="auto", choices=["auto", "left", "right"], help="auto：ボールの来る向きで選ぶ")
    ap.add_argument("--random", type=int, default=12, help="場面の数")
    ap.add_argument("--seed", type=int, default=1, help="場面の乱数の種（1・2：調整用、3〜：確かめ用）")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="この番号の場面だけを動かす（動画を作る時など）")
    ap.add_argument("--mirror_scene", action="store_true", help="場面を左右反転する（左右の差を調べるため）")
    ap.add_argument("--phase0", type=float, default=0.0, help="足の時間割の最初の位相（0：左足から、0.5：右足から）")
    ap.add_argument("--angle", type=float, default=None,
                    help="ボールの来る向き（°、＋は左から・−は右から）を決めた 1 場面だけを作る（issue #15 の動画用）")
    ap.add_argument("--aim_x", type=float, default=5.0, help="--angle の時：出会う所（前 m、横は 0）")
    ap.add_argument("--dist", type=float, default=8.0, help="--angle の時：ボールが転がり始める所の、出会う所からの距離（m）")
    ap.add_argument("--v_end", type=float, default=0.8, help="--angle の時：出会う所でのボールの速さ（m/s）")
    ap.add_argument("--shot", type=float, default=9.0, help="--angle の時：出会う所からゴールラインまで（m）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or ROOT / "out" / f"shoot_{args.name}")
    out.mkdir(parents=True, exist_ok=True)
    policy, cfg, _ = POLICY.load(args.name, args.params)
    rng = np.random.default_rng(args.seed)
    res = []
    for i in range(1 if args.angle is not None else args.random):
        scn = scenario(rng) if args.angle is None else fixed_scenario(args)
        if args.only is not None and i not in args.only:
            continue
        if args.mirror_scene:
            scn["b0"], scn["aim"] = (scn["b0"][0], -scn["b0"][1]), (scn["aim"][0], -scn["aim"][1])
            scn["goal"] = dict(scn["goal"], y=-scn["goal"]["y"])
            scn["come_deg"] = -scn["come_deg"]
        side = {"left": 0, "right": 1}.get(args.kick, 0 if scn["come_deg"] > 0 else 1)
        stem = f"shoot_s{args.seed}_{i:02d}" if args.angle is None else f"shoot_ang{args.angle:+.0f}"
        wr = play.video_writer(out / f"{stem}_{'left' if side == 0 else 'right'}{'_mirror' if args.mirror_scene else ''}.webm",
                               fps=25) if args.video else None
        r = play.run(scn, policy, cfg, side, wr, label=f"{args.name}・{'左' if side == 0 else '右'}足・" + (f"種 {args.seed} の {i + 1}" if args.angle is None else f"{'左' if scn['come_deg'] > 0 else '右'}から {abs(scn['come_deg']):.0f}°"),
                     phase0=args.phase0, goal=scn["goal"])
        if wr is not None:
            wr.close()
        r.update(scene=i, seed=args.seed, b0=np.round(scn["b0"], 2).tolist(), aim=np.round(scn["aim"], 2).tolist(),
                 v_end=round(scn["v_end"], 2), goal_x=round(scn["goal"]["x"], 2), come_deg=round(scn["come_deg"], 1))
        res.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    summ = dict(n=len(res), ok=sum(r["ok"] for r in res))
    for k in ("foot", "running", "ball", "stable", "no_double"):
        summ[k] = sum(bool(r.get("checks", {}).get(k)) for r in res)
    for k in ("left", "right"):
        rs = [r for r in res if r["side"] == k]
        summ[k] = f"{sum(r['ok'] for r in rs)}/{len(rs)}"
    print(json.dumps(dict(kick=args.kick, seed=args.seed, **summ), ensure_ascii=False))
    json.dump(dict(results=res, summary=summ), open(out / f"results_s{args.seed}_{args.kick}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
