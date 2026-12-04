#!/usr/bin/env python3
"""段階 1：学習した走る方策を、ふつうの MuJoCo（CPU、左右対称の体）で動かして測る。

速さの指令を区切りごとに変えて、区切りごとに次を測る（走り出しの 1 秒は除く）：
  ・実際の前への速さ（区切りの後半の平均）
  ・両足が同時に床に着いていた時間の割合と、1 回の最長（足が床から受ける縦の力が 1 N より大きい）
  ・両足が空中の時間の割合
  ・左右の足ごとの、床に着いている時間（1 回の平均）と歩幅（着いた所から次に同じ足が着いた所までの半分ではなく、
    反対の足が着いた所からの前への距離）。左右の差（%）
  ・倒れたか
押す試し（--push）：区切りの途中で、胴を横・前・後ろから押す。

    .venv/bin/python scripts/rl/eval_run.py --name run1 --video
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("JAX_PLATFORMS", "cpu")              # 学習（GPU）と同時に動かせるように、方策は CPU で動かす
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy as pl  # noqa: E402
import t1  # noqa: E402

DEBOUNCE = 0.03                                  # 着地の跳ねとみなす、離れている時間の上限（秒）
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SEGMENTS = [[3, 0.5, 0, 0], [4, 1.0, 0, 0], [4, 1.5, 0, 0], [4, 1.0, 0.2, 0], [4, 1.0, 0, 0.4], [4, 1.2, 0, 0]]
PUSHES = [[8.0, 50.0, 90.0], [12.0, 50.0, -90.0], [16.0, 50.0, 0.0], [20.0, 50.0, 180.0]]   # 時刻（秒）・力（N）・向き（度、胴から）


class video_writer:
    """動画を書く（OpenCV）。append_data に RGB の画像を渡す。.webm なら VP9（ブラウザ・GitHub で再生できる）、ほかは mp4v。"""

    def __init__(self, path, fps=50):
        import cv2
        self.cv2, self.path, self.fps, self.w = cv2, str(path), fps, None

    def append_data(self, img):
        if self.w is None:
            h, w = img.shape[:2]
            fourcc = "VP90" if self.path.endswith(".webm") else "mp4v"
            self.w = self.cv2.VideoWriter(self.path, self.cv2.VideoWriter_fourcc(*fourcc), self.fps, (w, h))
        self.w.write(self.cv2.cvtColor(img, self.cv2.COLOR_RGB2BGR))

    def close(self):
        if self.w is not None:
            self.w.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--segments", type=str, default=None, help='区切り（JSON）：[[長さ, 前, 横, 回る], ...]')
    ap.add_argument("--freq", type=float, default=1.8)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    segs = json.loads(args.segments) if args.segments else SEGMENTS
    out = Path(args.out or t1.ROOT / "out" / f"run_{args.name}")
    out.mkdir(parents=True, exist_ok=True)

    policy, cfg, _ = pl.load(args.name, args.params)
    m = t1.build_model()
    d = mujoco.MjData(m)
    d.qpos[:] = t1.home_qpos()
    d.ctrl[:] = d.qpos[7:7 + m.nu]
    mujoco.mj_forward(m, d)
    ctl = pl.RunController(m, policy, cfg, freq=args.freq)
    n_sub = int(round(0.02 / m.opt.timestep))
    wr = view = None
    if args.video:
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
        view = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 3.2, 115.0, -10.0
        fb, fs = ImageFont.truetype(FONT, 30, index=0), ImageFont.truetype(FONT, 22, index=0)
        wr = video_writer(out / ("video_push.webm" if args.push else "video.webm"))

    pushes = PUSHES if args.push else []
    t, fell = 0.0, False
    results = []
    on_prev = np.array([True, True])
    touch = [[], []]                                  # 足ごとの、着いた時刻と位置
    stance = [[], []]                                 # 足ごとの、床に着いていた時間
    t_on = [0.0, 0.0]
    t_off = [-1.0, -1.0]                              # 最後に離れた時刻
    t_last_on = [0.0, 0.0]                            # 最後に着いていた時刻
    done_st = [True, True]                            # その着地の、床に着いている時間を数え終えたか
    for si, (T, vx, vy, wz) in enumerate(segs):
        ctl.cmd = np.array([vx, vy, wz], dtype=float)
        rec = dict(v=[], dbl=0.0, dbl_max=0.0, air=0.0, n=0)
        cur_dbl, t_seg = 0.0, 0.0
        while t_seg < T - 1e-9:
            ctl.act_step(d)
            push = [p for p in pushes if p[0] <= t < p[0] + 0.1]
            d.xfrc_applied[ctl.trunk, :3] = 0.0
            if push:
                R = d.xmat[ctl.trunk].reshape(3, 3)
                yaw = np.arctan2(R[1, 0], R[0, 0]) + np.radians(push[0][2])
                d.xfrc_applied[ctl.trunk, :3] = push[0][1] * np.array([np.cos(yaw), np.sin(yaw), 0.0])
            for k in range(n_sub):
                mujoco.mj_step(m, d)
                # 床に着いた・離れた時刻は、シミュレーションの細かい刻み（0.002 秒）で測る
                ts = t + (k + 1) * m.opt.timestep
                # 0.03 秒より短く離れたのは、着地の跳ねとみなして同じ 1 回の着地に数える
                on = pl.foot_load(m, d, ctl.feet) > 1.0
                for f in range(2):
                    if on[f]:
                        if not on_prev[f] and ts - t_off[f] > DEBOUNCE:
                            touch[f].append((ts, d.xpos[ctl.feet[f]].copy()))
                            t_on[f] = ts
                        t_last_on[f] = ts
                    elif on_prev[f]:
                        t_off[f] = ts
                    if on_prev[f] is not None and not on[f] and t_last_on[f] > t_on[f] and ts - t_last_on[f] > DEBOUNCE \
                            and t_on[f] > 1.0 and not done_st[f]:
                        stance[f].append(t_last_on[f] - t_on[f])
                        done_st[f] = True
                    if on[f] and ts == t_on[f]:
                        done_st[f] = False
                on_prev = on
            t_seg += 0.02
            t += 0.02
            if d.qpos[2] < 0.45:
                fell = True
                break
            load = pl.foot_load(m, d, ctl.feet)
            on = load > 1.0
            if t > 1.0:
                rec["n"] += 1
                if on.all():
                    rec["dbl"] += 0.02
                    cur_dbl += 0.02
                    rec["dbl_max"] = max(rec["dbl_max"], cur_dbl)
                else:
                    cur_dbl = 0.0
                if not on.any():
                    rec["air"] += 0.02
            R = d.xmat[ctl.trunk].reshape(3, 3)
            yaw = np.arctan2(R[1, 0], R[0, 0])
            if t_seg > T / 2:
                rec["v"].append(np.cos(yaw) * d.qvel[0] + np.sin(yaw) * d.qvel[1])
            if wr is not None:
                cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.5]
                view.update_scene(d, camera=cam)
                frame = Image.new("RGB", (1280, 860), (0, 0, 0))
                frame.paste(Image.fromarray(view.render()), (0, 0))
                dr = ImageDraw.Draw(frame)
                st = "両足が空中" if not on.any() else ("両足が床" if on.all() else ("左足だけ" if on[0] else "右足だけ"))
                dr.text((20, 728), f"{t:5.1f} 秒　指令 前 {vx:.1f}・横 {vy:.1f} m/s・回る {wz:.1f} rad/s", fill=(255, 255, 255), font=fb)
                dr.text((20, 772), f"段階 1：走る方策（{args.name}）　床に着いている割合 {cfg.duty * 100:.0f} %"
                        + ("　胴を押す" if push else ""), fill=(140, 220, 255), font=fs)
                dr.text((20, 808), f"胴の速さ {np.hypot(d.qvel[0], d.qvel[1]):.2f} m/s　足の縦の力 左 {load[0]:4.0f} 右 {load[1]:4.0f} N",
                        fill=(255, 255, 255), font=fs)
                dr.text((960, 728), st, fill=(255, 220, 80) if not on.all() else (255, 90, 90), font=fb)
                wr.append_data(np.asarray(frame))
        n = max(rec["n"], 1)
        r = dict(segment=si + 1, cmd=[vx, vy, wz], seconds=round(t_seg, 2), fell=fell,
                 v_mean=round(float(np.mean(rec["v"])), 2) if rec["v"] else None,
                 double_ratio=round(rec["dbl"] / (n * 0.02), 3), double_max_s=round(rec["dbl_max"], 3),
                 flight_ratio=round(rec["air"] / (n * 0.02), 3))
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        if fell:
            break
    if wr is not None:
        wr.close()

    def steps(f):
        """足 f が着いた時、その直前に反対の足が着いた所からの前への距離（胴の向き）。"""
        out = []
        for tt, p in touch[f]:
            prev = [(t2, p2) for t2, p2 in touch[1 - f] if t2 < tt and tt > 1.0]
            if prev:
                q = prev[-1][1]
                out.append(float(np.linalg.norm((p - q)[:2])))
        return out

    st_l, st_r = steps(0), steps(1)
    summ = dict(name=args.name, fell=fell, seconds=round(t, 2),
                double_ratio=round(float(np.mean([r["double_ratio"] for r in results])), 4),
                double_max_s=max(r["double_max_s"] for r in results),
                flight_ratio=round(float(np.mean([r["flight_ratio"] for r in results])), 3),
                stance_left_s=round(float(np.mean(stance[0])), 3), stance_right_s=round(float(np.mean(stance[1])), 3),
                step_left_m=round(float(np.mean(st_l)), 3), step_right_m=round(float(np.mean(st_r)), 3))
    summ["stance_diff_pct"] = round(abs(summ["stance_left_s"] - summ["stance_right_s"]) / max(summ["stance_left_s"], 1e-6) * 100, 1)
    summ["step_diff_pct"] = round(abs(summ["step_left_m"] - summ["step_right_m"]) / max(summ["step_left_m"], 1e-6) * 100, 1)
    print(json.dumps(summ, ensure_ascii=False))
    json.dump(dict(segments=results, summary=summ), open(out / ("result_push.json" if args.push else "result.json"), "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
