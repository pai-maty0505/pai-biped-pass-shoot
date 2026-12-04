#!/usr/bin/env python3
"""段階 2〜4：走りながら蹴る方策を、ふつうの MuJoCo（CPU、左右対称の体）で 1 回ずつ蹴らせて、README の基準で測る。

ボールの置き方は学習の環境（run_kick_env.RunKick）と同じ（蹴る 1 歩の真ん中の時刻に振る足先が通るあたり。転がるボールは
そこを決めた速さで通るように手前から転がす）。ボールの位置と速さはシミュレーターの値を方策に渡す（目で測るのは段階 5）。
左足・右足を同じ数ずつ、乱数の種を変えて試す。

1 回の成功（すべて満たす）：
  ・決めた足で当てる（ボールに最初に触れたのが、蹴る足の足先の部品。ほかの所で触れない）
  ・当たる前の 1 秒間ずっと、胴が前へ 0.8 m/s 以上（転がるボールなら、当たる直前のボールが 0.3 m/s 以上）
  ・ボールが 3 m 以上進む。進んだ向きと、当たった瞬間の胴の正面のずれが ±10° 以内
  ・当たった後 2 秒間、倒れない。胴の傾き 15° 以内、胴の向きの変わり 15° 以内
  ・走り出して 1 秒後から当たった 2 秒後まで、両足が同時に床に着いている時間が 1 回 0.04 秒以下、合わせて 1 % 以下

    .venv/bin/python scripts/rl/eval_kick.py --name kick1 --n 25
    .venv/bin/python scripts/rl/eval_kick.py --name kick1 --n 3 --video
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

EVAL_VX = float(os.environ["EVAL_VX"]) if "EVAL_VX" in os.environ else None   # 調べるためだけ：走る指令（m/s）を決める
EVAL_BX = float(os.environ["EVAL_BX"]) if "EVAL_BX" in os.environ else None   # 調べるためだけ：ボールを置く前の位置（学習の ball_x）を決める
EVAL_WZ = float(os.environ["EVAL_WZ"]) if "EVAL_WZ" in os.environ else None   # 調べるためだけ：蹴る前後の回る指令（蹴る足の側へ回るのが＋）
EVAL_HEAD = tuple(float(x) for x in os.environ["EVAL_HEAD"].split(",")) if "EVAL_HEAD" in os.environ else None   # 調べるためだけ：首の角度（左右,上下 rad）
KICK_TRACE = os.environ.get("KICK_TRACE", "0") == "1"   # 調べるためだけ：蹴る 1 歩の前後の観測・胴の速さ・ボールを記録する（11/05）


def rot2(a, v):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])
import t1  # noqa: E402
from eval_run import FONT, video_writer  # noqa: E402

DEBOUNCE = 0.03


class KickController(pl.RunController):
    """走る観測 ＋ 蹴る予定の観測（run_kick_env と同じ並び）。"""

    def __init__(self, m, policy, cfg, freq=1.8):
        super().__init__(m, policy, cfg, freq)
        self.k = None
        self.step = 0
        self.vt_fixed = None
        self.bq = m.jnt_qposadr[m.joint("ball_free").id]
        self.bv = m.jnt_dofadr[m.joint("ball_free").id]

    def yaw(self, d):
        R = d.xmat[self.trunk].reshape(3, 3)
        return np.arctan2(R[1, 0], R[0, 0])

    def predict(self, p, v, t):
        sp = np.linalg.norm(v)
        if sp < 1e-6:
            return p.copy()
        tt = min(t, sp / t1.ROLL_DECEL)
        return p + v / sp * (sp * tt - 0.5 * t1.ROLL_DECEL * tt ** 2)

    def kick_obs(self, d):
        k = self.k
        if k is None:
            return np.zeros(10 if self.cfg.get("kick_vt_obs", False) else 9)
        yaw = self.yaw(d)
        cy, sy = np.cos(yaw), np.sin(yaw)
        seen = self.step >= k["place"]
        bp, bvw = d.qpos[self.bq:self.bq + 2], d.qvel[self.bv:self.bv + 2]
        t_mid = max(((k["start"] + k["end"]) / 2 - self.step) * self.dt, 0.0)
        vp = self.predict(bp, bvw, t_mid) - d.xpos[self.trunk, :2]
        rel = np.array([cy * vp[0] + sy * vp[1], -sy * vp[0] + cy * vp[1]])
        bvl = np.array([cy * bvw[0] + sy * bvw[1], -sy * bvw[0] + cy * bvw[1]])
        t_to = np.clip((k["start"] - self.step) * self.dt, 0.0, 1.5)
        during = k["start"] <= self.step <= k["end"]
        ko = np.hstack([1.0, k["side"] == 0, k["side"] == 1, t_to, during,
                        rel if seen else np.zeros(2), bvl if seen else np.zeros(2)])
        if self.cfg.get("kick_vt_obs", False):                  # 蹴った直後のボールの速さの目標（パス。biped-pass-shoot P1）
            ko = np.hstack([ko, k.get("vt", 0.0)])
        return ko

    def obs(self, d):
        return np.hstack([self.base_obs(d), self.kick_obs(d)]).astype(np.float32)

    def act_step(self, d):
        a = super().act_step(d)
        self.step += 1
        return a

    def schedule(self, side, rng, moving, side_p=0.0, behind_p=0.0):
        """run_kick_env.RunKick._schedule と同じ決め方（self.step・self.phase は、次の観測の時のもの）。"""
        c = self.cfg
        d_ = c.duty
        f = self.freq
        ph = (self.phase + (0.0 if side == 0 else 0.5)) % 1.0
        delta = (d_ - ph) % 1.0
        extra = np.ceil(max(c.kick_lead * f - delta, 0.0))
        start = self.step + int(round((delta + extra) / (f * self.dt)))
        swing = int(round((1 - d_) / (f * self.dt)))
        mid = start + swing // 2
        if moving:
            place = mid - int(round(rng.uniform(*c.roll_t) / self.dt))
        else:
            place = start - int(round(rng.uniform(*c.place_lead) / self.dt))
        self.k = dict(side=side, start=start, end=start + swing, place=max(place, self.step + 1), moving=moving,
                      bx=rng.uniform(*c.ball_x) if EVAL_BX is None else EVAL_BX, by=rng.uniform(-c.ball_y, c.ball_y),
                      vc=rng.uniform(*c.ball_v), phi=rng.uniform(-c.ball_come, c.ball_come))
        if self.cfg.get("kick_vt_obs", False):                    # 速さの目標（古い方策では乱数を使わない＝前と同じ場面）
            self.k["vt"] = self.vt_fixed if self.vt_fixed is not None else rng.uniform(*self.cfg.kick_vt)
        if side_p > 0 and rng.random() < side_p:                 # 蹴る足の側の横から（シュート。issue #11）
            self.k["phi"] = rng.uniform(*c.get("ball_come_side", [1.05, 1.6])) * (1.0 if side == 0 else -1.0)
        if behind_p > 0 and rng.random() < behind_p:             # 蹴る足の側の斜め後ろから、遅く（スルーパス。biped-pass-shoot P2-B）
            self.k["phi"] = rng.uniform(*c.get("ball_come_behind", [1.6, 2.9])) * (1.0 if side == 0 else -1.0)
            self.k["vc"] = rng.uniform(*c.get("ball_v_behind", [0.0, 1.0]))

    def place_ball(self, d):
        """蹴る 1 歩の真ん中の時刻に振る足先が通るはずの所へ置く（転がるなら、手前から転がす）。"""
        k = self.k
        yaw = self.yaw(d)
        cy, sy = np.cos(yaw), np.sin(yaw)
        t_c = ((k["start"] + k["end"]) / 2 - self.step) * self.dt
        v = self.cmd
        v_w = np.array([cy * v[0] - sy * v[1], sy * v[0] + cy * v[1]])
        lat = (t1.FOOT_Y if k["side"] == 0 else -t1.FOOT_Y) + k["by"]
        spot = d.xpos[self.trunk, :2] + v_w * t_c + np.array([cy * k["bx"] - sy * lat, sy * k["bx"] + cy * lat])
        xy, vel = spot, np.zeros(2)
        if k["moving"]:
            phi = yaw + np.pi + k["phi"]
            u = np.array([np.cos(phi), np.sin(phi)])
            s0 = k["vc"] + t1.ROLL_DECEL * t_c
            xy = spot - u * (k["vc"] * t_c + 0.5 * t1.ROLL_DECEL * t_c ** 2)
            vel = u * s0
        d.qpos[self.bq:self.bq + 7] = [xy[0], xy[1], t1.BALL_R, 1, 0, 0, 0]
        d.qvel[self.bv:self.bv + 6] = [vel[0], vel[1], 0, -vel[1] / t1.BALL_R, vel[0] / t1.BALL_R, 0]


def ball_contacts(m, d, ball_geom):
    """ボールに触れている体の部品（床を除く）。"""
    out = set()
    for k in range(d.ncon):
        c = d.contact[k]
        if ball_geom in (c.geom1, c.geom2):
            other = c.geom2 if c.geom1 == ball_geom else c.geom1
            b = m.geom_bodyid[other]
            if b != 0:
                out.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b))
    return out


def trial(policy, cfg, side, seed, moving, video=None, label="", hard=False, side_p=0.0, vt=None, behind_p=0.0):
    """hard：揺さぶりを入れる（当たった 0〜0.5 秒後に胴を 60 N で 0.1 秒押す・床の摩擦 0.5〜1.2・体の部品の重さ ×0.95〜1.05）。
    ボールの重さは変えない（重さを変えると転がりの減速が大きく変わるモデルのため。run_env.domain_randomize を参照）。"""
    rng = np.random.default_rng(seed)
    m = t1.build_model(ball=True, leg_ball=True)
    push = None
    if hard:
        hr = np.random.default_rng(seed + 55555)
        m.geom_friction[m.geom("floor").id, 0] = hr.uniform(0.5, 1.2)
        hr.uniform(0.38, 0.48)                             # （乱数の並びを変えないため）
        for b in range(1, m.nbody):
            if b != m.body("ball").id:
                m.body_mass[b] *= hr.uniform(0.95, 1.05)
        push = dict(delay=hr.uniform(0.0, 0.5), ang=hr.uniform(-np.pi, np.pi), force=60.0)
    d = mujoco.MjData(m)
    q = t1.home_qpos()
    d.qpos[:7 + m.nu] = q
    d.qpos[7 + m.nu:] = [0.0, 100.0, t1.BALL_R, 1, 0, 0, 0]
    d.ctrl[:] = q[7:7 + m.nu]
    mujoco.mj_forward(m, d)
    ctl = KickController(m, policy, cfg, freq=rng.uniform(1.7, 1.9))
    ctl.vt_fixed = vt                                  # 速さの目標を決める（None なら kick_vt の範囲から選ぶ）
    ctl.cmd = np.array([rng.uniform(*cfg.kick_vx), 0.0, 0.0])
    if EVAL_VX is not None:                             # 調べるためだけ：走る指令を決める（11/05）
        ctl.cmd[0] = EVAL_VX
    ball_geom = m.geom("ball_geom").id
    kick_foot = t1.FEET[side]
    n_sub = int(round(0.02 / m.opt.timestep))
    noslip = t1.BallNoSlip(m)
    t_sched = rng.uniform(2.5, 3.5)
    t, touch_t, first_body, fell = 0.0, None, None, False
    touch = dict()
    hist = []                                      # (時刻, 胴の前の速さ)
    on_prev = np.array([True, True])
    dbl_total, dbl_cur, dbl_max, dbl_n = 0.0, 0.0, 0.0, 0
    post_tilt, post_yaw, lift_max = 0.0, 0.0, 0.0
    trace = []
    T_end = None
    view = cam = None
    if video is not None:
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
        view = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 3.5, 120.0, -15.0
        fb, fs = ImageFont.truetype(FONT, 28, index=0), ImageFont.truetype(FONT, 22, index=0)
    while True:
        if ctl.k is None and t >= t_sched:
            ctl.schedule(side, rng, moving, side_p, behind_p)
        if ctl.k is not None and ctl.step == ctl.k["place"]:
            ctl.place_ball(d)
        if EVAL_HEAD is not None:                           # 調べるためだけ：首の左右・上下の角度を決める（11/05）
            d.ctrl[m.actuator("AAHead_yaw").id], d.ctrl[m.actuator("Head_pitch").id] = EVAL_HEAD
        if EVAL_WZ is not None and ctl.k is not None:      # 調べるためだけ：蹴る 1 歩の 0.3 秒前から終わりまで、蹴る足と反対の側へ回る指令（11/05）
            on_ = ctl.k["start"] - 15 <= ctl.step <= ctl.k["end"]
            ctl.cmd[2] = EVAL_WZ * (1.0 if side == 0 else -1.0) if on_ else 0.0
        ctl.act_step(d)
        if KICK_TRACE and ctl.k is not None and ctl.k["start"] - 30 <= ctl.step <= ctl.k["end"] + 15:   # 調べるためだけ：蹴る 1 歩の前後
            y_ = ctl.yaw(d)
            trace.append(dict(t=round(t, 2), step_rel=ctl.step - ctl.k["start"], ko=np.round(ctl.kick_obs(d), 3).tolist(),
                              v_trunk=round(float(np.cos(y_) * d.qvel[0] + np.sin(y_) * d.qvel[1]), 3),
                              ball_true=np.round(rot2(-y_, d.qpos[ctl.bq:ctl.bq + 2] - d.xpos[ctl.trunk, :2]), 3).tolist(),
                              ball_v=round(float(np.linalg.norm(d.qvel[ctl.bv:ctl.bv + 2])), 3), touched=touch_t is not None,
                              cmd=np.round(ctl.cmd, 3).tolist(), wz=round(float(d.qvel[5]), 3)))
        d.xfrc_applied[ctl.trunk, :3] = 0.0
        if push is not None and touch_t is not None and touch_t + push["delay"] <= t < touch_t + push["delay"] + 0.1:
            d.xfrc_applied[ctl.trunk, :3] = push["force"] * np.array([np.cos(push["ang"]), np.sin(push["ang"]), 0.0])
        for _ in range(n_sub):
            bv_prev = d.qvel[ctl.bv:ctl.bv + 2].copy()        # 当たる直前のボールの速さ用
            mujoco.mj_step(m, d)
            noslip(d)                                           # ボールは滑らない（t1.noslip_step。学習と同じ）
            on = pl.foot_load(m, d, ctl.feet) > 1.0
            if t > 1.0 and (T_end is None or t < T_end):
                dbl_n += 1
                if on.all():
                    dbl_cur += m.opt.timestep
                    dbl_total += m.opt.timestep
                    dbl_max = max(dbl_max, dbl_cur)
                else:
                    dbl_cur = 0.0
            if first_body is None and ctl.k is not None and ctl.step > ctl.k["place"]:
                bodies = ball_contacts(m, d, ball_geom)
                if bodies:
                    first_body = sorted(bodies)[0] if kick_foot not in bodies else kick_foot
                    touch_t = t
                    yaw = ctl.yaw(d)
                    touch = dict(t=t, yaw=yaw, pos=d.qpos[ctl.bq:ctl.bq + 2].copy(), ball_speed_before=float(np.linalg.norm(bv_prev)),
                                 others=sorted(bodies - {kick_foot}))
                    T_end = t + 2.0
            if touch_t is not None and "v_kick" not in touch and t - touch_t >= 0.16:   # 当てて 0.16 秒後の、当たった時の胴の正面の向きの速さ
                u_ = np.array([np.cos(touch["yaw"]), np.sin(touch["yaw"])])
                touch["v_kick"] = float(np.dot(d.qvel[ctl.bv:ctl.bv + 2], u_))
            elif first_body is not None and t - touch_t < 0.3:
                bodies = ball_contacts(m, d, ball_geom) - {kick_foot}
                touch["others"] = sorted(set(touch.get("others", [])) | bodies)
        t += 0.02
        yaw = ctl.yaw(d)
        hist.append((t, np.cos(yaw) * d.qvel[0] + np.sin(yaw) * d.qvel[1]))
        if d.qpos[2] < 0.45:
            fell = True
        if touch_t is not None and t - touch_t <= 1.0:            # 当てて 1 秒の間の、ボールの浮き（床に置いた時の中心から）
            lift_max = max(lift_max, float(d.qpos[ctl.bq + 2]) - t1.BALL_R)
        if touch_t is not None and t - touch_t <= 2.0:
            R = d.xmat[ctl.trunk].reshape(3, 3)
            post_tilt = max(post_tilt, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
            post_yaw = max(post_yaw, abs(float(np.degrees((yaw - touch["yaw"] + np.pi) % (2 * np.pi) - np.pi))))
        if video is not None:
            cam.lookat[:] = [d.qpos[0] + 0.5, d.qpos[1], 0.4]
            view.update_scene(d, camera=cam)
            frame = Image.new("RGB", (1280, 840), (0, 0, 0))
            frame.paste(Image.fromarray(view.render()), (0, 0))
            dr = ImageDraw.Draw(frame)
            st = "両足が空中" if not on.any() else ("両足が床" if on.all() else ("左足だけ" if on[0] else "右足だけ"))
            dr.text((20, 728), f"{t:5.1f} 秒　{label}　{'左足' if side == 0 else '右足'}で蹴る　指令 前 {ctl.cmd[0]:.2f} m/s",
                    fill=(255, 255, 255), font=fb)
            msg = f"胴の速さ {hist[-1][1]:.2f} m/s　ボールの速さ {np.linalg.norm(d.qvel[ctl.bv:ctl.bv + 2]):.2f} m/s"
            if first_body:
                msg += f"　当たった所：{first_body}"
            dr.text((20, 775), msg, fill=(140, 220, 255), font=fs)
            if cfg.get("kick_vt_obs", False) and ctl.k is not None:      # パスの強さ（P1）
                vk = f"　蹴った速さ（当てて 0.16 秒後）{touch['v_kick']:.2f} m/s" if "v_kick" in touch else ""
                dr.text((20, 805), f"蹴った直後のボールの速さの目標 {ctl.k['vt']:.1f} m/s{vk}", fill=(255, 230, 80), font=fs)
            dr.text((980, 728), st, fill=(255, 220, 80) if not on.all() else (255, 90, 90), font=fb)
            video.append_data(np.asarray(frame))
        done_t = (touch_t + 4.0) if touch_t is not None else (ctl.k["end"] * 0.02 + 2.0 if ctl.k else 1e9)
        if fell or t >= done_t:
            break
    bp = d.qpos[ctl.bq:ctl.bq + 2]
    r = dict(side="left" if side == 0 else "right", seed=seed, moving=moving, vx_cmd=round(float(ctl.cmd[0]), 2),
             fell=fell, touched=first_body)
    if touch_t is None:
        r.update(ok=False, why="当たらない")
        return r
    pre = [v for tt, v in hist if touch_t - 1.0 <= tt <= touch_t]
    disp = bp - touch["pos"]
    dist = float(np.linalg.norm(disp))
    ang = float(np.degrees((np.arctan2(disp[1], disp[0]) - touch["yaw"] + np.pi) % (2 * np.pi) - np.pi))
    r.update(touch_t=round(float(touch_t), 2), pre_v_min=round(float(min(pre)), 2), ball_speed_before=round(touch["ball_speed_before"], 2),
             others=touch["others"], dist=round(dist, 2), dir_deg=round(ang, 1),
             lift_max=round(lift_max, 3), post_tilt_deg=round(post_tilt, 1), **(dict(kick_trace=trace) if KICK_TRACE else {}), post_yaw_deg=round(post_yaw, 1),
             double_ratio=round(dbl_total / max(dbl_n * m.opt.timestep, 1e-6), 4), double_max_s=round(dbl_max, 3))
    vt_mode = cfg.get("kick_vt_obs", False)
    if vt_mode:
        r.update(vt=round(float(ctl.k["vt"]), 2), v_kick=round(touch.get("v_kick", 0.0), 2),
                 vt_err=round(touch.get("v_kick", 0.0) - float(ctl.k["vt"]), 2))
    checks = dict(foot=first_body == kick_foot and not touch["others"],
                  running=min(pre) >= 0.8 and (not moving or touch["ball_speed_before"] >= 0.3),
                  ball=(dist >= 3.0 and abs(ang) <= 10.0) if not vt_mode else (abs(ang) <= 5.0 and abs(r["vt_err"]) <= 0.4),
                  stable=not fell and post_tilt <= 15.0 and post_yaw <= 15.0,
                  no_double=dbl_max <= 0.04 and r["double_ratio"] <= 0.01)
    r["checks"] = checks = {k: bool(v) for k, v in checks.items()}
    r["ok"] = all(checks.values())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--n", type=int, default=25, help="足ごとの回数")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--moving", type=float, default=None, help="転がるボールの割合（省くと設定のまま）")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--hard", action="store_true", help="揺さぶりを入れる（段階 4）")
    ap.add_argument("--side_ball", type=float, default=0.0, help="転がるボールのうち、蹴る足の側の横から来るものの割合（シュート）")
    ap.add_argument("--behind_ball", type=float, default=0.0, help="転がるボールのうち、蹴る足の側の斜め後ろから来る遅いものの割合（スルーパス）")
    ap.add_argument("--vt", type=float, default=None, help="蹴った直後のボールの速さの目標を決める（速さの目標を観測に持つ方策だけ）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or t1.ROOT / "out" / f"kick_{args.name}")
    out.mkdir(parents=True, exist_ok=True)
    policy, cfg, _ = pl.load(args.name, args.params)
    moving_p = cfg.moving_p if args.moving is None else args.moving
    res = []
    for i in range(args.n):
        for side in (0, 1):
            seed = args.seed + i
            moving = bool(np.random.default_rng(seed + 7919).random() < moving_p)
            wr = video_writer(out / f"kick_{i:02d}_{'L' if side == 0 else 'R'}.webm") if args.video else None
            r = trial(policy, cfg, side, seed, moving, wr, label=f"{args.name} {i + 1}/{args.n}", hard=args.hard,
                      side_p=args.side_ball if moving else 0.0, vt=args.vt, behind_p=args.behind_ball if moving else 0.0)
            if wr is not None:
                wr.close()
            res.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    summ = {}
    for s in ("left", "right"):
        rs = [r for r in res if r["side"] == s]
        summ[s] = dict(n=len(rs), ok=sum(r["ok"] for r in rs),
                       **{k: sum(bool(r.get("checks", {}).get(k)) for r in rs) for k in ("foot", "running", "ball", "stable", "no_double")})
        dirs = [r["dir_deg"] for r in rs if "dir_deg" in r and r.get("checks", {}).get("foot")]
        summ[s]["dir_mean"] = round(float(np.mean(dirs)), 1) if dirs else None
        summ[s]["dir_std"] = round(float(np.std(dirs)), 1) if dirs else None
    print(json.dumps(summ, ensure_ascii=False))
    json.dump(dict(results=res, summary=summ), open(out / "results.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
