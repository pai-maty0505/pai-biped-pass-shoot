#!/usr/bin/env python3
"""動画の一部を GIF にする（issue の中でそのまま見られるように）。

    .venv/bin/python scripts/make_gif.py <動画> <GIF> --start 3.5 --end 6.5 [--width 640] [--fps 12.5]
    .venv/bin/python scripts/make_gif.py <動画> <GIF> --around 4.8 --before 1.5 --after 2.0   # その時刻のまわり
"""
import argparse

import cv2
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("gif")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--around", type=float, default=None, help="この時刻（秒）のまわりを切り出す")
    ap.add_argument("--before", type=float, default=1.5)
    ap.add_argument("--after", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--crop_w", type=int, default=None, help="左からこの幅だけを使う（目の画像などを除く時）")
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    t0 = args.start if args.around is None else max(args.around - args.before, 0.0)
    t1 = args.end if args.around is None else args.around + args.after
    step = max(int(round(fps / args.fps)), 1)
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = i / fps
        if (t0 is None or t >= t0) and (t1 is None or t <= t1) and i % step == 0:
            if args.crop_w:
                f = f[:, :args.crop_w]
            h, w = f.shape[:2]
            f = cv2.resize(f, (args.width, int(round(h * args.width / w))), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.FASTOCTREE))
        i += 1
    if not frames:
        raise SystemExit("切り出す画像がない")
    frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"{args.gif}：{len(frames)} 枚（{t0}〜{t1} 秒）")


if __name__ == "__main__":
    main()
