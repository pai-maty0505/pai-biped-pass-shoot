#!/usr/bin/env python3
"""動画を小さくする（リポジトリと issue に載せるため）。縦横を scale 倍、1 秒のコマ数を fps にして書く。
出力が .mp4 なら H.264（たいていのソフトで開ける。imageio-ffmpeg の ffmpeg で書く）、.webm なら VP9。

    .venv/bin/python scripts/shrink_video.py <元の動画> <小さくした動画.mp4> [--scale 0.5] [--fps 25]
"""
import argparse

import cv2


class Mp4Writer:
    """H.264・yuv420p の mp4（pip の OpenCV は H.264 を書けないので、ffmpeg に生のコマを渡す。11/06）。"""

    def __init__(self, path, fps, size):
        import imageio_ffmpeg
        self.gen = imageio_ffmpeg.write_frames(path, size, fps=fps, codec="libx264", pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
                                               quality=None, output_params=["-crf", "23", "-preset", "slow", "-movflags", "+faststart"],
                                               macro_block_size=2)
        self.gen.send(None)

    def write(self, f):
        self.gen.send(f.tobytes())

    def release(self):
        self.gen.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=25.0)
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.src)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(round(fps_in / args.fps)), 1)
    out, i, n = None, 0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = f.shape[:2]
            W, H = int(w * args.scale) // 2 * 2, int(h * args.scale) // 2 * 2
            if out is None:
                if args.dst.endswith(".mp4"):
                    out = Mp4Writer(args.dst, fps_in / step, (W, H))
                else:
                    out = cv2.VideoWriter(args.dst, cv2.VideoWriter_fourcc(*"VP90"), fps_in / step, (W, H))
            out.write(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
            n += 1
        i += 1
    out.release()
    print(f"{args.dst}：{n} コマ")


if __name__ == "__main__":
    main()
