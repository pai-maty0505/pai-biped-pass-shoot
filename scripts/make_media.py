#!/usr/bin/env python3
"""パスとシュートの 1 場面を、issue に載せる形の動画と絵にする（11/06）。

    .venv/bin/python scripts/make_media.py --preset scripts/presets/r8_6.env --seed 4 --only 1 --name far_ok_R
    .venv/bin/python scripts/make_media.py --preset scripts/presets/r8_6.env --seed 3 --only 2 --mirror --name far_ok_L

作るもの（--media・--results のフォルダへ）：
  <name>.mp4         全体のカメラ＋右上に上から見た図＋右下にゴールを真上から写すカメラ（下にボールのゴールラインからの前後 m）
  <name>_thumb.png   上の動画の、出し手が蹴った 0.3 秒後の 1 コマ（issue の見出しの下に載せる動かない絵）
  <name>.gif         上の動画の、出し手が蹴る 0.5 秒前からゴールの 0.5 秒後まで（issue の中でそのまま見られる）
  <name>_touch.gif   受け手が蹴る瞬間の前後（真上・横から 0.02 秒ごと）
  <name>_goal.png    ボールがゴールラインを越える前後（ゴールの真上から 0.02 秒ごと）
  results/<name>/results_s<種>.json   場面の結果（コマンド・設定・コミットつき）

場面は eval_pass.sh と同じ（--seed の種の --only 番目。--mirror は左右反転で、歩きの位相を 0.5 ずらす）。
あらゆるケースの表の場面は --cell lat:near --random 4（eval_grid.sh の種ごとの場面の数）で同じものになる。
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# あらゆるケースの表のマス（scripts/eval_grid.sh と同じ値）
GRID_ANG = dict(thru="10,30", diag="30,60", lat="60,100", back="30,60", side="75,105", front="110,150")
GRID_S = dict(thru="1.0,5.0", diag="1.5,8.0", lat="2.5,8.0", back="1.5,8.0", side="2.5,9.0", front="1.0,9.0")
GRID_XK = dict(thru="-4.0,9.0", diag="-2.0,9.0", lat="0.0,11.0", back="-2.0,9.0", side="0.0,13.0", front="2.0,20.0")
GRID_D = dict(near="3,5", mid="5,7", far="7,10")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"   # scripts/rl/eval_run.py と同じ


def make_thumb(video, t, dst, width=800, title=""):
    """動画の t 秒のコマを、動かない絵（PNG）にする。issue には動く GIF でなくこれを載せる
    （GitHub の動く絵の表示で、見出しと絵が入れ違って見えたことがあったので。11/06）。"""
    import cv2
    c = cv2.VideoCapture(str(video))
    c.set(cv2.CAP_PROP_POS_FRAMES, round(t * (c.get(cv2.CAP_PROP_FPS) or 25.0)))
    ok, f = c.read()
    if not ok:
        raise RuntimeError(f"{video} の {t:.2f} 秒のコマが読めない")
    h, w = f.shape[:2]
    f = cv2.resize(f, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    if title:                                             # 絵の上に見出しを書き込む（入れ違っても分かるように）
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        band = Image.new("RGB", (width, 44), (0, 0, 0))
        ImageDraw.Draw(band).text((10, 6), title, font=ImageFont.truetype(FONT, 26, index=0), fill=(255, 255, 255))
        f = np.vstack([np.array(band)[:, :, ::-1], f])
    cv2.imwrite(str(dst), f)


def read_preset(path):
    """KEY=VALUE の行（# はコメント）。ARGS は pass_play.py の引数、ほかは環境変数。"""
    env, args = {}, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, v = line.split("=", 1)
        if k == "ARGS":
            args = v.split()
        else:
            env[k] = v
    return env, args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, help="設定の組（scripts/presets/*.env）")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--only", type=int, required=True, help="種の中の場面の番号（0 から）")
    ap.add_argument("--mirror", action="store_true", help="左右反転の場面")
    ap.add_argument("--name", required=True, help="出力の名前（例 far_ok_R）")
    ap.add_argument("--media", default="docs/media/r8")
    ap.add_argument("--results", default="docs/results/r8/media2")
    ap.add_argument("--width", type=int, default=800, help="GIF の幅")
    ap.add_argument("--scale", type=float, default=1.0, help="リポジトリに入れる mp4 の縮め方（1 なら元の大きさ。H.264 なので 1 本 2 MB ほど）")
    ap.add_argument("--env", nargs="*", default=[], help="設定の組の後から上書きする環境変数（KEY=VALUE。例 ADAPT_D=3,5）")
    ap.add_argument("--cell", default=None, help="あらゆるケースの表のマス（例 lat:near。eval_grid.sh と同じ場面になる）")
    ap.add_argument("--title", default="", help="見出しの絵の上に書き込む見出し（例 成功：横パス・遠い 出し手が左から）")
    ap.add_argument("--random", type=int, default=None, help="pass_play.py の --random（eval_grid.sh の種ごとの場面の数に合わせる）")
    args = ap.parse_args()

    env_p, pp_args = read_preset(ROOT / args.preset)
    if args.cell:                                         # eval_grid.sh のマスと同じ（パスの角・置き場所・道のり）
        typ, dist = args.cell.split(":")
        env_p.update(ADAPT_ANG=GRID_ANG[typ], ADAPT_S=GRID_S[typ], ADAPT_XK=GRID_XK[typ], ADAPT_D=GRID_D[dist])
    env_p.update(kv.split("=", 1) for kv in args.env)
    if args.random is not None:
        pp_args = [a for a in pp_args]
        pp_args[pp_args.index("--random") + 1] = str(args.random)
    tmp = ROOT / "out" / "media_tmp" / args.name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    env = dict(os.environ, **env_p, CLOSE_SHOTS=str(tmp / "close"))
    cmd = [sys.executable, "scripts/pass_play.py", *pp_args, "--seed", str(args.seed), "--only", str(args.only),
           "--video", "--out", str(tmp)] + (["--mirror_scene", "--phase0", "0.5"] if args.mirror else [])
    print("動かす：", " ".join(f"{k}={v}" for k, v in env_p.items()), " ".join(cmd), flush=True)
    with open(tmp / "log.txt", "w") as lf:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

    res_f = next(tmp.glob("results_s*.json"))
    r = json.loads(res_f.read_text())["results"][0]
    p_t, rc = r["passer"].get("touch_t"), r["receiver"]
    t0 = max((p_t or 3.0) - 0.5, 0.0)
    if rc.get("touch_t") is not None and r.get("goal_t") is not None:
        t1 = rc["touch_t"] + r["goal_t"] + 0.5
    elif rc.get("touch_t") is not None:
        t1 = rc["touch_t"] + 1.5
    else:
        t1 = t0 + 5.0

    media, results = ROOT / args.media, ROOT / args.results / args.name
    media.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    webm = next(tmp.glob("*.webm"))                      # pass_play.py が書く元の動画（OpenCV は H.264 を書けないので VP9）
    mp4 = media / f"{args.name}.mp4"                      # 載せるのは H.264 の mp4（たいていのソフトで開ける。11/06）
    subprocess.run([sys.executable, "scripts/shrink_video.py", str(webm), str(mp4), "--scale", str(args.scale)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "scripts/make_gif.py", str(mp4), str(media / f"{args.name}.gif"),
                    "--start", f"{t0:.2f}", "--end", f"{t1:.2f}", "--width", str(args.width)], cwd=ROOT, check=True)
    make_thumb(mp4, (p_t or 3.0) + 0.3, media / f"{args.name}_thumb.png", args.width, args.title)
    for kind, ext in (("touch", "gif"), ("goal", "png")):
        hits = glob.glob(str(tmp / "close" / f"*_{kind}.{ext}"))
        if hits:
            shutil.copy(hits[0], media / f"{args.name}_{kind}.{ext}")
        else:
            print(f"（{kind} の絵はない：受け手が蹴らなかった・ゴールに近づかなかった）")
    shutil.copy(res_f, results / res_f.name)

    # 確かめるための要点
    print(f"結果：{'成功' if r['ok'] else '失敗'}  ゴール {r.get('goal')}  失敗の判定 {[k for k, v in r['checks'].items() if not v]}")
    if rc.get("touch_t") is not None:
        print(f"受け手：{rc['touch_t']:.2f} 秒に {rc['touched']} が当たり、ボール {rc.get('ball_speed_before')} → {r.get('shot_speed')} m/s")
    if r.get("goal_t") is not None:
        print(f"ゴールラインを越えた：{rc['touch_t'] + r['goal_t']:.2f} 秒（ゴールの中心から横 {r.get('goal_y')} m）")
    print(f"出力：{media}/{args.name}.{{mp4,gif}}, _thumb.png, _touch.gif, _goal.png  結果：{results}")


if __name__ == "__main__":
    main()
