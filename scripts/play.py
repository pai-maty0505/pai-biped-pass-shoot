#!/usr/bin/env python3
"""段階 5・6：本番の場面。目（ステレオカメラ）でボールを測り、転がる道筋を予測して、出会う所と蹴る 1 歩を決め、
走りながら（両足が同時に床に着かずに）、決めた足で、転がってくるボールを体の正面へ蹴る。

  ・ロボットは原点で +x を向いて立ち、すぐに走り出す（走る・蹴るは学習した 1 つの左右対称の方策）
  ・ボールは 11〜16 m 先から、狙う所（前 4〜7 m・横 ±1 m）でちょうど 0.4〜1.2 m/s になるように、外から転がす
    （ロボットに動いているボールを見せるため。転がりと跳ね返りは物理のまま）
  ・目で測った位置の並びに、一定の減速で転がる式を当てはめて道筋を予測する。ボールの本当の位置は方策にも計画にも使わない
  ・道筋の上で、蹴る足の線（胴から横へ FOOT_Y）がボールを通るように、横の速さと向きを直しながら走る
  ・蹴る足が振られる 1 歩のうち、真ん中の時刻に胴がボールの X_OFF 手前に来るものを探し、間に合う走る速さを決める。
    その 1 歩の LEAD 秒前に「蹴る予定」を方策に伝え（学習と同じく、そこからは前の速さの指令を変えない）、
    SHOW 秒前からは目で測ったボールの予測位置と速さを伝える
  ・左右の足で、計画の値（線の横の位置・前の距離など）は同じ（鏡写し）。足ごとの補正はしない

成功の基準は README 1.（eval_kick.py と同じ）。

    .venv/bin/python scripts/play.py --name kick3 --kick left --random 12 --seed 1
    .venv/bin/python scripts/play.py --name kick3 --kick right --random 2 --seed 1 --video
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
sys.path.insert(0, str(Path(__file__).resolve().parent / "rl"))
import policy as pl  # noqa: E402
import t1  # noqa: E402
import vision as vz  # noqa: E402
from eval_kick import KickController, ball_contacts  # noqa: E402
from eval_run import FONT, video_writer  # noqa: E402

ROOT = t1.ROOT
CTRL_DT = 0.02
EYE_EVERY = int(os.environ.get("EYE_EVERY", 1))   # 目は指令ごと（50 Hz。11/04 に決めた。それまでは 2 回ごとの 25 Hz）。1 回分遅れて使う
FREQ = 1.8                       # 足の時間割の周波数（学習した 1.6〜2.0 Hz の真ん中）
LEAD = 1.6                       # 蹴る 1 歩が始まるこれだけ前（以上）に、蹴る予定を伝える（学習の kick_lead と同じ）
X_OFF = 0.28                     # 蹴る 1 歩の真ん中で、ボールの中心は胴の前この距離（学習で置いた範囲 0.10〜0.45 の真ん中）
# ロボットは指令より約 15 % 速く走り、ボールの予測も後で遠くへずれる。その差し引きで、遅いボールほど予定より近づきすぎて
# すねに当たる（issue #10）。真ん中の時刻のボールの速さで X_OFF を変える：X_OFF + K_XOFF × (V_XOFF − 速さ)
K_XOFF = float(os.environ.get("PLAY_K_XOFF", 0.0))   # 目の不具合を直し、走る速さを見込むと要らなくなった（issue #12）
SPEED_GAIN = float(os.environ.get("PLAY_SPEED_GAIN", 1.14))   # 実際の走る速さ ÷ 指令（約 1.14。issue #10・#12）
V_XOFF = 1.05
X_OFF_RANGE = (0.18, 0.42)
SHOW_STATIC = 0.75               # 止まったボール：蹴る 1 歩が始まるこれだけ前から位置を伝える（学習 0.6〜0.9 秒前に置いた）
SHOW_MOVING = 1.25               # 転がるボール：蹴る 1 歩の真ん中のこれだけ前から（学習 1.0〜1.5 秒前に転がした）
V_WAIT = 1.2                     # 道筋が分かるまでの走る速さ（0.9 では、遠くで止まりかけるボールに間に合わなかった）
# 蹴る時の前へ走る速さの指令（README 0.1 の「蹴る時のきまり」）。kick5b の学習の範囲は 1.0〜1.6。上を 1.75 に広げると、真横から
# 来るボールに間に合う 1 歩が見つかり、1.6 より速く蹴った 17 回はすべて成功した（issue #13）。下は 0.85：遅れて来るボールに
# 合わせて遅く走って蹴る。これより遅い指令では、当たる前の実際の速さが基準の 0.8 m/s を下回ることがある（issue #15）
V_RANGE = (float(os.environ.get("PLAY_V_LO", 0.85)), float(os.environ.get("PLAY_V_HI", 1.75)))
V_PREF = 1.3
V_SLOW = float(os.environ.get("PLAY_V_SLOW", 0.6))   # ボールが近すぎる時の走る速さ（学習した走る指令の範囲 0.6〜1.8 の中）
PLAN_LAT = os.environ.get("PLAY_PLAN_LAT", "1") == "1"   # 蹴る 1 歩を、ボールが蹴る足の線の近くに来るかでも選ぶ（issue #15）
LAT_RATE = float(os.environ.get("PLAY_LAT_RATE", 0.3))  # 予定の 1 歩までに寄せられる横の速さの見込み（m/s。横へ走る・向きを変える）
BALL_V_MIN = 0.35                 # 当たる時にボールがこれ以上の速さで転がっている 1 歩だけを選ぶ（基準は 0.3 m/s）
VY_MAX = 0.3                     # 予定の前の横の速さの指令の上限（学習 ±0.3）
K_LAT = 1.0                      # 横のずれ → 横の速さ
K_HEAD = 2.0                     # 横のずれ → 向きを変える強さ（soccer と同じ）
HEAD_MAX = 0.6                   # 胴の向きは +x からこれ以内（rad）
LAT_COMMIT = 0.12                # 蹴る足の線とボールの横のずれがこれより小さくなるまで、予定を決めない
# 予定の後も ±0.3 の指令で直せる方策（kick4 から）の時。0.3 → 0.5 で予定を決められない場面が減った（issue #9）。遅れて来るボールで
# 寄せるのが間に合わないので 0.5 → 0.7 にした（シュートの広げた調整用の場面で 予定なし 18 → 9。issue #15）
LAT_COMMIT_WIDE = float(os.environ.get("PLAY_LAT_WIDE", 0.7))
STEER_STOP = 0.2                 # 蹴る 1 歩が始まるこれだけ前からは、横・回るの指令も変えない
# 転がり始めてこれだけ後から、ボールへ寄せ始める（道筋の推定は 0.5 秒から）。斜め前から来るボールで、予定を決めてよくなる
# 時（T_COMMIT）に横のずれが大きすぎて決められないのを防ぐ（issue #13）
T_STEER = float(os.environ.get("PLAY_T_STEER", 0.5))
T_COMMIT = 0.8                   # 転がり始めてこれだけ後から、予定を決めてよい（早いと道筋の推定がまだ不正確。issue #9）
AFTER_RUN = 2.5                  # 蹴った後に走り続ける時間
# ゴール（シュートの時だけ。サッカーの公式の大きさ）
GOAL_HALF = 3.66                 # ポストの内側の間の半分（幅 7.32 m）
GOAL_H = 2.44                    # クロスバーの下までの高さ
POST_R = 0.06                    # ポストとクロスバーの半径（太さ 12 cm。ゴールラインの幅も同じ）
NET_D = 1.5                      # ネットの奥行き
NET_SOLREF = [0.02, 1.0]         # ネットの当たり方（跳ね返り 7 → 0.9 m/s。[0.05, 2.0] より柔らかいとボールがネットを抜ける）
AIM_MARGIN = 1.0                 # 胴の向きは、出会う所からゴールのポストの内側よりこれだけ内を向く範囲に収める
V_AFTER_GOAL = float(os.environ.get("PLAY_V_AFTER", 1.0))   # シュートの後に走る速さの指令（ゴールにぶつからないように。0 なら蹴る時のまま）
WZ_AFTER = 0.3                   # 蹴った後に、当たった時の向きを保つ回る速さの指令の上限
KICKED_V = float(os.environ.get("PLAY_KICKED_V", 6.0))   # 当たった後の蹴る観測で、ボールが胴の正面へ飛ぶと見込む速さ（0 で前のやり方。issue #15）
KOBS_AFTER = float(os.environ.get("PLAY_KOBS_AFTER", 0.3))   # 当たった後も「蹴る予定中」の観測を渡す時間（学習は 2 秒。前は 0.3 秒で「予定なし」）
TRUE_KOBS = os.environ.get("PLAY_TRUE_KOBS", "0")   # 調べるためだけ（合否の評価には使わない）：蹴る観測のボールを正解にする（1：いつも、pre：当たる前だけ、post：当たった後だけ）
DEBUG = bool(os.environ.get("PLAY_DEBUG"))   # 調べる時だけ、0.2 秒ごとの様子を出す


def rot(yaw, v):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def lookat(pos, target):
    """カメラの xyaxes（右・上）を、pos から target を見る向きで返す。"""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.concatenate([x, np.cross(x, f)]).tolist()


def add_goal(spec, goal):
    """ゴール：ポスト 2 本・クロスバー・ネット（奥と横と上）・ゴールライン。ゴールラインの手前の端が x = goal["x"]。
    ネットは本物のようにボールの勢いを吸い取る（跳ね返りを強く抑える当たり方）。ボール（priority 1）より優先する。
    固い板のままだと、7 m/s で入ったボールが 5.6 m/s で跳ね返ってゴールの前 4.6 m まで転がり出て、走ってきたロボットが
    つまずいた（issue #13）"""
    gx, gy, r = goal["x"], goal.get("y", 0.0), POST_R
    white, net = [0.95, 0.95, 0.95, 1.0], dict(rgba=[0.9, 0.9, 0.9, 0.25], priority=2, solref=NET_SOLREF)
    cyl, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    w = spec.worldbody
    for sgn in (-1, 1):
        y = gy + sgn * (GOAL_HALF + r)
        w.add_geom(name=f"post_{'r' if sgn < 0 else 'l'}", type=cyl, fromto=[gx + r, y, 0.0, gx + r, y, GOAL_H + 2 * r],
                   size=[r, 0, 0], rgba=white)
        w.add_geom(type=box, pos=[gx + 2 * r + NET_D / 2, y + sgn * 0.01, GOAL_H / 2], size=[NET_D / 2, 0.01, GOAL_H / 2], **net)
    w.add_geom(name="crossbar", type=cyl, fromto=[gx + r, gy - GOAL_HALF - 2 * r, GOAL_H + r, gx + r, gy + GOAL_HALF + 2 * r, GOAL_H + r],
               size=[r, 0, 0], rgba=white)
    w.add_geom(type=box, pos=[gx + 2 * r + NET_D, gy, GOAL_H / 2], size=[0.01, GOAL_HALF + 2 * r, GOAL_H / 2], **net)
    w.add_geom(type=box, pos=[gx + 2 * r + NET_D / 2, gy, GOAL_H + 2 * r], size=[NET_D / 2, GOAL_HALF + 2 * r, 0.01], **net)
    w.add_geom(type=box, pos=[gx + r, gy, 0.001], size=[r, 20.0, 0.001], rgba=white, contype=0, conaffinity=0)   # ゴールライン


def goal_window(goal, b):
    """ボールの所 b から、ゴールのポストの内側より AIM_MARGIN だけ内を向く胴の向きの範囲（rad）。ゴールがなければ +x から ±HEAD_MAX。"""
    if goal is None:
        return -HEAD_MAX, HEAD_MAX
    dx = max(goal["x"] - b[0], 1.0)
    c = float(np.arctan2(goal.get("y", 0.0) - b[1], dx))
    tol = float(np.arctan(max(GOAL_HALF - AIM_MARGIN, 0.3) / dx))
    return c - min(tol, HEAD_MAX), c + min(tol, HEAD_MAX)


def come_angle(scn):
    """ボールの来る向き（°）：出会う所から見た、ボールが転がり始めた所の向きを、+x（ゴールへ走る向き）から測る。
    ＋は左から、−は右から。90° が真横、0° が真正面。"""
    b0, a = np.array(scn["b0"], float), np.array(scn["aim"], float)
    return float(np.degrees(np.arctan2(b0[1] - a[1], b0[0] - a[0])))


def draw_topview(scn, goal, robot, yaw, ball, robot_tr, ball_tr, size=(320, 420), font=None):
    """上から見た図（シュートの動画用）。上が +x（ゴールへ走る向き）。ゴール・出会う所・ボールの来る道筋と角度・
    ロボット（向きつき）とボールの今の位置と跡を描く。issue #15（ボールの角度が分かるように）"""
    W, H = size
    gx = goal["x"] if goal is not None else 12.0
    x_lo, x_hi = -1.0, gx + 2.2                       # 上下に入れる範囲（m）
    sc = min(H / (x_hi - x_lo), W / 19.0)               # 1 m あたりの画素
    def px(p):                                          # 世界 (x, y) → 図の (u, v)。左が +y
        return (W / 2 - p[1] * sc, H - (p[0] - x_lo) * sc)
    im = Image.new("RGB", (W, H), (24, 70, 30))
    dr = ImageDraw.Draw(im)
    for xg in range(int(np.ceil(x_lo)), int(x_hi) + 1):   # 1 m ごとの線
        dr.line([px((xg, -20)), px((xg, 20))], fill=(34, 84, 40))
    for yg in range(-10, 11):
        dr.line([px((x_lo, yg)), px((x_hi, yg))], fill=(34, 84, 40))
    if goal is not None:
        gy = goal.get("y", 0.0)
        dr.line([px((gx, -20)), px((gx, 20))], fill=(235, 235, 235), width=2)                    # ゴールライン
        net = [px((gx, gy - GOAL_HALF)), px((gx + NET_D, gy - GOAL_HALF)), px((gx + NET_D, gy + GOAL_HALF)), px((gx, gy + GOAL_HALF))]
        dr.line(net, fill=(200, 200, 200), width=1)
        for sg in (-1, 1):
            u, v = px((gx, gy + sg * GOAL_HALF))
            dr.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(255, 255, 255))                         # ポスト
    a, b0 = np.array(scn["aim"], float), np.array(scn["b0"], float)
    ang = come_angle(scn)
    # ボールの来る道筋（転がり始め → 出会う所）と、その向きの矢印
    dr.line([px(b0), px(a)], fill=(255, 170, 60), width=2)
    d_ = (a - b0) / max(np.linalg.norm(a - b0), 1e-6)
    tip = a - d_ * 0.35
    for s_ in (-1, 1):
        w_ = tip - d_ * 0.6 + np.array([-d_[1], d_[0]]) * 0.35 * s_
        dr.line([px(tip), px(w_)], fill=(255, 170, 60), width=2)
    # 角度：出会う所から +x の線と、ボールの来る向きの間の弧
    dr.line([px(a), px(a + np.array([2.4, 0.0]))], fill=(255, 255, 255), width=1)
    r_ = 1.6 * sc
    u0, v0 = px(a)
    th0 = -90.0                                         # 図の上（+x）
    th1 = -90.0 - ang                                   # PIL の角度は時計回り
    dr.arc([u0 - r_, v0 - r_, u0 + r_, v0 + r_], min(th0, th1), max(th0, th1), fill=(255, 230, 80), width=2)
    dr.ellipse([u0 - 4, v0 - 4, u0 + 4, v0 + 4], outline=(255, 255, 255), width=2)            # 出会う所
    mid = np.radians(-25.0 if ang > 0 else 25.0)        # 数字は +x の線の、道筋と反対の側に置く（小さい角度でも線と重ならない）
    lab = a + 1.6 * np.array([np.cos(mid), np.sin(mid)])
    lu, lv = px(lab)
    side_ = "左" if ang > 0 else "右"
    if font is not None:
        dr.text((lu - 14, lv - 12), f"{abs(ang):.0f}°", fill=(255, 230, 80), font=font)
    # 跡と今の位置
    if len(ball_tr) > 1:
        dr.line([px(q) for q in ball_tr], fill=(255, 140, 0), width=1)
    if len(robot_tr) > 1:
        dr.line([px(q) for q in robot_tr], fill=(150, 200, 255), width=1)
    u, v = px(ball)
    dr.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(255, 140, 0))
    f_ = np.array([np.cos(yaw), np.sin(yaw)]); l_ = np.array([-f_[1], f_[0]])
    tri = [robot + f_ * 0.6, robot - f_ * 0.3 + l_ * 0.3, robot - f_ * 0.3 - l_ * 0.3]
    dr.polygon([px(q) for q in tri], fill=(150, 200, 255), outline=(255, 255, 255))
    if font is not None:
        dr.rectangle([0, 0, W, 50], fill=(0, 0, 0))
        dr.text((8, 2), "上から見た図（上がゴールの向き）", fill=(255, 255, 255), font=font)
        dr.text((8, 25), f"ボールの来る向き：{side_}から {abs(ang):.0f}°", fill=(255, 230, 80), font=font)
    return im


def build_scene(goal=None):
    spec = t1.build_spec(ball=True, leg_ball=True)
    if goal is not None:
        add_goal(spec, goal)
    vz.add_eyes(spec)
    spec.delete(spec.material("groundplane"))
    spec.delete(spec.texture("groundplane"))
    spec.add_texture(name="grass", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.20, 0.45, 0.20], rgb2=[0.18, 0.40, 0.18], width=300, height=300)
    spec.add_material(name="groundplane", textures=["", "grass"], texuniform=True, texrepeat=[4, 4], reflectance=0.0)
    spec.worldbody.add_camera(name="face", pos=[0.9, -0.7, 1.15], xyaxes=lookat([0.9, -0.7, 1.15], [0.05, 0.0, 1.0]), fovy=30)
    spec.worldbody.add_light(pos=[1.5, 0, 6], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = max(1600, vz.EYE_W), max(900, vz.EYE_H)   # 目の画像（2K）も描けるように
    return t1.compile_spec(spec)


class VisionKickController(KickController):
    """蹴る予定の観測を、目で測ったボールの予測から作る（シミュレーターの正解は使わない）。"""

    def __init__(self, m, policy, cfg, freq=FREQ):
        super().__init__(m, policy, cfg, freq)
        self.kobs = np.zeros(9)

    def kick_obs(self, d):
        return self.kobs


def scenario(rng):
    """ランダムな場面：ボールの最初の位置・狙う所・そこでの速さ・転がす時刻。"""
    ax, ay = rng.uniform(4.0, 7.0), rng.uniform(-1.0, 1.0)
    dist, ang = rng.uniform(7.0, 9.0), rng.uniform(-0.45, 0.45)      # 狙う所から見たボールの最初の位置（前から ±26°）
    b0 = (ax + dist * np.cos(ang), ay + dist * np.sin(ang))
    return dict(b0=b0, aim=(ax, ay), v_end=rng.uniform(0.4, 1.2), t_roll=1.0)


def run(scn, policy, cfg, side, video=None, label="", phase0=0.0, goal=None):
    """phase0：足の時間割の最初の位相（0：左足から、0.5：右足から）。
    goal：シュートの時のゴール（{"x": ゴールラインの手前の端, "y": 真ん中}）。ある時は、胴の向きをゴールへ向く範囲に収め、
    成功の基準の「体の正面へ ±10°」の代わりに「ボール全体がゴールラインを、ポストの間・クロスバーの下で越える」を使う。"""
    m = build_scene(goal)
    d = mujoco.MjData(m)
    q = t1.home_qpos()
    d.qpos[:7 + m.nu] = q
    ctl = VisionKickController(m, policy, cfg)
    ctl.phase = phase0
    bq, bv = ctl.bq, ctl.bv
    d.qpos[bq:bq + 7] = [scn["b0"][0], scn["b0"][1], t1.BALL_R, 1, 0, 0, 0]
    d.ctrl[:] = q[7:7 + m.nu]
    a_yaw, a_pitch = m.actuator("AAHead_yaw").id, m.actuator("Head_pitch").id
    neck = np.array([0.0, 0.3])
    d.ctrl[a_pitch] = neck[1]
    mujoco.mj_forward(m, d)
    eyes, kf, rp = vz.Eyes(m), vz.BallFilter(), vz.RollPredictor()
    ball_geom = m.geom("ball_geom").id
    kick_foot = t1.FEET[side]
    lat_sign = 1.0 if side == 0 else -1.0
    # 予定の後に直せる横・回る速さの指令は、方策が学習した範囲（kick3 は ±0.1、kick4 は ±0.3）。広ければ、横のずれが大きくても予定を決める
    lim_vy, lim_wz = float(cfg.kick_vy[1]), float(cfg.kick_wz[1])
    lat_commit = LAT_COMMIT if lim_vy <= 0.1 + 1e-6 else LAT_COMMIT_WIDE
    n_sub = int(round(CTRL_DT / m.opt.timestep))
    noslip = t1.BallNoSlip(m)

    view = None
    if video is not None:
        view, face = mujoco.Renderer(m, 720, 1280), mujoco.Renderer(m, 240, 320)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = (3.6, 125.0, -16.0) if goal is None else (5.0, 20.0, -14.0)
        fb, fs = ImageFont.truetype(FONT, 30, index=0), ImageFont.truetype(FONT, 20, index=0)

    mode, rolled = "wait", False
    pending, seen, last_seen = [], None, -1.0
    st = None                                              # 転がる道筋（目で測ったもの）
    k_start = k_end = None
    cmd_fixed = None
    log = dict(side="left" if side == 0 else "right")
    touch, touch_t, first_body, fell = {}, None, None, False
    goal_res, goal_info = None, {}                           # シュートの時：ゴールに入ったか（決まるまで None）
    hist, on_prev = [], np.array([True, True])
    dbl_total, dbl_cur, dbl_max, dbl_n = 0.0, 0.0, 0.0, 0
    post_tilt = post_yaw = 0.0
    robot_tr, ball_tr = [], []                       # 上から見た図の跡（動画だけ）
    t_after = None
    run_start = 0.0
    step = 0
    while True:
        t = d.time
        # ボールを外から転がす（狙う所でちょうど v_end の速さに）
        if not rolled and t >= scn["t_roll"]:
            dv = np.array(scn["aim"]) - d.qpos[bq:bq + 2]
            dist = float(np.linalg.norm(dv))
            sp = np.sqrt(scn["v_end"] ** 2 + 2 * vz.ROLL_DECEL * dist)
            vv = dv / dist * sp
            d.qvel[bv:bv + 6] = [vv[0], vv[1], 0.0, -vv[1] / t1.BALL_R, vv[0] / t1.BALL_R, 0.0]
            rolled = True
            log["roll_speed"] = round(float(sp), 2)

        # 目で見る（50 Hz、1 回分遅れて使う）
        if step % EYE_EVERY == 0:
            seen = eyes.look(d)
            pending.append((t, seen))
            if len(pending) > 1:
                t_use, use = pending.pop(0)
                # ボールは床の上を転がるので、目からの向きの線と床（高さ BALL_R）の交点を使う（遠くでは視差より正確）。
                # 片目にしか映らない時もこれで測れる
                z = use.get("pos_ground", use["pos"])
                if z is not None:
                    kf.update(t_use, z, 0.5 * float(np.linalg.norm(z - d.cam_xpos[eyes.cam["left_eye"]])))
                    rp.add(t_use, z)
                if use["ray"] is not None:
                    last_seen = t_use
            fit = rp.fit(t) if (rolled and t > scn["t_roll"] + 0.5) else None
            if fit is not None and fit["speed"] > 0.15:
                st = dict(fit, t=t)                        # st["p"]・st["v"] は時刻 st["t"] のもの
        yaw = ctl.yaw(d)
        p_now = d.xpos[ctl.trunk, :2].copy()
        v_now = float(rot(-yaw, d.qvel[:2])[0])

        def kobs_after(during_):
            # 当たった後の蹴る観測（issue #15）。目の予測は蹴られる前の転がり方のままなので、そのまま渡すと「ボールがまだ足元へ
            # 来る」と伝わり、方策が体を回してボールを追った（蹴った後に向きが 15° より変わる失敗の多く）。当たったこと（足の衝撃）は
            # ロボット自身で分かるので、当たった後は「当たった時の所（目の予測）から、当たった時の胴の正面へ KICKED_V で飛ぶ」と
            # 見込んだ値を渡す（学習では本当の、蹴られたボールの位置と速さを渡している）
            u = np.array([np.cos(log["_yaw_touch"]), np.sin(log["_yaw_touch"])])
            b_est = log["_ball_touch_est"] + u * KICKED_V * (t - touch_t)
            return np.hstack([1.0, side == 0, side == 1, 0.0, during_, rot(-yaw, b_est - p_now), rot(-yaw, u * KICKED_V)])

        def ball_at(tt):
            if st is not None:
                return vz.RollPredictor.at(st, tt + t - st["t"])
            return kf.x[:2].copy() if kf.x is not None else None

        # 計画
        if mode == "wait":
            ctl.cmd = np.array([V_WAIT, 0.0, float(np.clip(-2.0 * yaw, -0.5, 0.5))])
            if st is not None and t > scn["t_roll"] + T_STEER:
                mode = "run"
        if mode == "run":
            # 蹴る足が振られる 1 歩ごとに、真ん中の時刻に胴がボールの X_OFF 手前に来る走る速さを求め、
            # 学習した範囲（V_RANGE）で間に合い、その時ボールがまだ転がっている（BALL_V_MIN 以上）一番早い 1 歩を選ぶ。
            # 寄せる先（向きと横）と予定は、同じ 1 歩で決める
            # PLAN_LAT（issue #15）：速さだけでなく、その 1 歩の時にボールが蹴る足の線の近くまで来ているかでも選ぶ。
            # ボールが遅れて来る時は、ボールが足の線まで来る遅い 1 歩を選び、それに合わせて遅く走る。
            # 横のずれは、その時までに寄せられる分（LAT_RATE × 時間）を引いて、LAT_COMMIT_WIDE 以下なら合うとする
            plan = None
            v_need = []                                     # 1 歩ごとの、間に合うのに要る速さ
            cands = []                                      # 学習した範囲の速さで間に合い、ボールが転がっている 1 歩
            for k in range(8):
                ph = (ctl.phase + (0.0 if side == 0 else 0.5)) % 1.0
                t_start = (((cfg.duty - ph) % 1.0) + k) / ctl.freq
                if t_start < LEAD:
                    continue
                t_mid = t_start + (1 - cfg.duty) / (2 * ctl.freq)
                b = ball_at(t_mid)
                rel_k = rot(-yaw, b - p_now)
                D = float(rel_k[0])
                vb_mid = float(np.linalg.norm(vz.RollPredictor.vel(st, t_mid + t - st["t"]))) if st is not None else None
                rolling = vb_mid is None or vb_mid >= BALL_V_MIN
                x_off = X_OFF if vb_mid is None else float(np.clip(X_OFF + K_XOFF * (V_XOFF - vb_mid), *X_OFF_RANGE))
                v = (D - x_off) / t_mid / SPEED_GAIN          # 前へ走る速さの指令（実際は指令の SPEED_GAIN 倍で走る）
                if rolling:
                    v_need.append(v)
                lat_over = abs(-rel_k[1] + lat_sign * t1.FOOT_Y) - LAT_RATE * t_mid - lat_commit
                if V_RANGE[0] <= v <= V_RANGE[1] and rolling:
                    cands.append((lat_over, (v, t_start, t_mid, b)))
                    if not PLAN_LAT or lat_over <= 0.0:
                        break
            if cands:
                plan = cands[-1][1] if (not PLAN_LAT or cands[-1][0] <= 0.0) else min(cands, key=lambda c: c[0])[1]
            best = plan
            tgt = best if best is not None else None
            b_aim = tgt[3] if tgt is not None else ball_at(1.5)
            rel = rot(-yaw, b_aim - p_now)
            e_lat = -rel[1] + lat_sign * t1.FOOT_Y         # 蹴る足の線（胴から横へ ±FOOT_Y）とボールのずれ（＋：胴が左へ行き過ぎ）
            vy = float(np.clip(-K_LAT * e_lat, -VY_MAX, VY_MAX))
            # 横へ走るのは遅い（0.3 m/s の指令で実際は約 0.17 m/s）ので、向きも変えて蹴る足の線をボールへ寄せる（soccer と同じ）。
            # 蹴る向きは当たった瞬間の胴の正面なので、+x から HEAD_MAX までは向きを変えてよい
            head = yaw - np.arctan(K_HEAD * e_lat / max(rel[0] - X_OFF, 0.8))
            head = float(np.clip(head, *goal_window(goal, b_aim)))
            wz = float(np.clip(2.0 * (head - yaw), -0.5, 0.5))
            if tgt is not None:
                vx = tgt[0]
            elif v_need and max(v_need) < V_RANGE[0]:
                vx = V_SLOW                                 # ボールが近すぎる（どの 1 歩でも速さが足りすぎる）：遅くして待つ
            else:
                vx = V_RANGE[1]                             # 遠すぎる、またはボールが止まりそう：急ぐ
            vx = min(vx, max(v_now, 0.3) + 0.5)
            ctl.cmd = np.array([vx, vy, wz])
            # 記録だけ：予定を決めなかった理由を、制御の 1 回ごとに数える。間に合う 1 歩がない（none：ボールが止まりそう、
            # close：学習した速さより遅く走らないと合わない、far：速く走らないと合わない）・まだ LEAD より先・速さの差・横のずれ
            if touch_t is None:
                if plan is None:
                    why = "none" if not v_need else ("close" if max(v_need) < V_RANGE[0] else "far")
                elif plan[1] > LEAD + 1.0 / ctl.freq:
                    why = "lead"
                else:
                    bad_v, bad_l = abs(plan[0] * SPEED_GAIN - v_now) >= 0.35, abs(e_lat) >= lat_commit
                    why = "dv_lat" if bad_v and bad_l else ("dv" if bad_v else ("lat" if bad_l else "ok"))
                w_ = log.setdefault("wait_why", {})
                w_[why] = w_.get(why, 0) + 1
                if step % 5 == 0:                           # 0.1 秒ごと：時刻・理由・1 歩ごとの要る速さ・横のずれ・予定の 1 歩の始まり
                    log.setdefault("wait_trace", []).append(
                        [round(t, 2), why, [round(x, 2) for x in v_need[:4]], round(e_lat * 100), round(plan[1], 2) if plan else None])
            if (plan is not None and t > scn["t_roll"] + T_COMMIT and plan[1] <= LEAD + 1.0 / ctl.freq
                    and abs(plan[0] * SPEED_GAIN - v_now) < 0.35
                    and abs(e_lat) < lat_commit):
                mode = "kick"
                ctl.k = dict(side=side, start=ctl.step + int(round(plan[1] / CTRL_DT)),
                             end=ctl.step + int(round((plan[1] + (1 - cfg.duty) / ctl.freq) / CTRL_DT)))
                k_start, k_end = t + plan[1], t + plan[1] + (1 - cfg.duty) / ctl.freq
                cmd_fixed = np.array([plan[0], float(np.clip(vy, -lim_vy, lim_vy)), float(np.clip(wz, -lim_wz, lim_wz))])
                ctl.cmd = cmd_fixed.copy()
                log.update(commit_t=round(t, 2), v_cmd=round(plan[0], 2), e_lat_commit_cm=round(e_lat * 100, 1),
                           ball_dist_commit=round(float(np.linalg.norm(d.qpos[bq:bq + 2] - p_now)), 2))
                log["_pred_mid"] = plan[3].copy()
                log["_commit"] = dict(p=p_now.copy(), yaw=yaw, v=plan[0], t=t, t_mid=t + plan[2], v_now=v_now)
                if st is not None:                          # 記録だけ：予定を決めた時の、目で測った道筋の位置・速さと本当の値の差（ボールの進む向き・横）
                    u_ = d.qvel[bv:bv + 2] / max(float(np.linalg.norm(d.qvel[bv:bv + 2])), 1e-6)
                    R_ = np.array([u_, [-u_[1], u_[0]]])
                    log["fit_err_p_cm"] = np.round(R_ @ (vz.RollPredictor.at(st, t - st["t"]) - d.qpos[bq:bq + 2]) * 100, 1).tolist()
                    log["fit_err_v"] = np.round(R_ @ (vz.RollPredictor.vel(st, t - st["t"]) - d.qvel[bv:bv + 2]), 3).tolist()
                    log["ball_v_commit"] = round(float(np.linalg.norm(d.qvel[bv:bv + 2])), 2)
                log["_pred_mid_m01"] = ball_at(plan[2] - 0.1).copy()
        if mode == "kick" and "_pred_mid" in log and "pred_err_mid_cm" not in log and touch_t is None \
                and t >= (k_start + k_end) / 2 - 0.1:
            # 予定を決めた時の、蹴る 1 歩の真ん中の 0.1 秒前の時刻のボールの予測と、その時刻の本当の位置の差（胴の向きの座標で
            # 前・横）。真ん中の時刻で比べると、その前に蹴られていて（1 歩の約 4 割の所で当たる）、飛び出したボールと比べてしまう
            log["pred_err_mid_cm"] = np.round(rot(-yaw, log["_pred_mid_m01"] - d.qpos[bq:bq + 2]) * 100, 1).tolist()
            log["pred_err_now_cm"] = np.round(rot(-yaw, ball_at(0.0) - d.qpos[bq:bq + 2]) * 100, 1).tolist()
        if mode == "kick":
            t_to = k_start - t
            t_mid_rem = (k_start + k_end) / 2 - t
            during = k_start <= t <= k_end
            b_mid = ball_at(max(t_mid_rem, 0.0))
            rel = rot(-yaw, b_mid - p_now)
            if t < k_start - STEER_STOP:                     # 予定の後も、学習した範囲（lim_vy・lim_wz）で横と向きを直す
                e_lat = -rel[1] + lat_sign * t1.FOOT_Y
                head = yaw - np.arctan(K_HEAD * e_lat / max(rel[0], 0.5))
                head = float(np.clip(head, *goal_window(goal, b_mid)))
                ctl.cmd = np.array([cmd_fixed[0], float(np.clip(-K_LAT * e_lat, -lim_vy, lim_vy)),
                                    float(np.clip(2.0 * (head - yaw), -lim_wz, lim_wz))])
            show = t_mid_rem <= SHOW_MOVING if st is not None else t_to <= SHOW_STATIC
            bvel = rot(-yaw, vz.RollPredictor.vel(st, t - st["t"])) if st is not None else np.zeros(2)   # 今のボールの速さ（学習と同じ）
            if TRUE_KOBS == "1" or (TRUE_KOBS == "pre" and touch_t is None) or (TRUE_KOBS == "post" and touch_t is not None):   # 調べるためだけ
                rel = rot(-yaw, ctl.predict(d.qpos[bq:bq + 2].copy(), d.qvel[bv:bv + 2].copy(), max(t_mid_rem, 0.0)) - p_now)
                bvel = rot(-yaw, d.qvel[bv:bv + 2])
            ctl.kobs = np.hstack([1.0, side == 0, side == 1, np.clip(t_to, 0.0, 1.5), during,
                                  rel if show else np.zeros(2), bvel if show else np.zeros(2)])
            if touch_t is not None and KICKED_V > 0.0 and "_ball_touch_est" in log:
                ctl.kobs = kobs_after(during)
            if during and "rel_start_cm" not in log:            # 蹴る 1 歩が始まった時に方策へ伝えた、真ん中の時刻のボール（胴から）
                log["rel_start_cm"] = np.round(rel * 100, 1).tolist()
                c = log["_commit"]
                # 予定の時の胴の向きで前へ：予定どおりに走った場合より余分に進んだ距離と、真ん中の時刻のボールの予測が動いた距離
                log["over_run_cm"] = round(float(rot(-c["yaw"], p_now - c["p"])[0] - c["v"] * (t - c["t"])) * 100, 1)
                log["pred_shift_cm"] = round(float(rot(-c["yaw"], b_mid - log["_pred_mid"])[0]) * 100, 1)
                log["v_commit_now"] = round(float(c["v_now"]), 2)
                log["t_commit_start"] = round(float(t - c["t"]), 2)
                log["v_start_now"] = round(v_now, 2)
            if touch_t is not None:                          # 当たったらすぐ、当たった時の向きを保つ（蹴る前の回る指令が残ると、向きが 15° より変わった。issue #10）
                ctl.cmd = np.array([cmd_fixed[0], 0.0, float(np.clip(-2.0 * (yaw - log.get("_yaw_touch", yaw)), -WZ_AFTER, WZ_AFTER))])
            if t >= ((touch_t + 0.3) if touch_t is not None else k_end + 0.6):
                mode, t_after = "after", t
                ctl.kobs = kobs_after(False) if touch_t is not None and KICKED_V > 0.0 and "_ball_touch_est" in log and t - touch_t < KOBS_AFTER else np.zeros(9)
                ctl.k = None
                ctl.cmd = np.array([cmd_fixed[0], 0.0, 0.0])
        if mode == "after":
            ctl.cmd = np.array([V_AFTER_GOAL if goal is not None and V_AFTER_GOAL > 0 else cmd_fixed[0], 0.0,
                                float(np.clip(-2.0 * (yaw - log.get("_yaw_touch", yaw)), -WZ_AFTER, WZ_AFTER))])
            ctl.kobs = kobs_after(False) if touch_t is not None and KICKED_V > 0.0 and "_ball_touch_est" in log and t - touch_t < KOBS_AFTER else np.zeros(9)

        if DEBUG and step % 10 == 0 and mode == "run":
            print(f"[調べ] e_lat {e_lat:+.2f} 予定 {None if plan is None else np.round(plan[:3], 2)} 要る速さ {np.round(v_need, 2)}", flush=True)
        if DEBUG and step % 10 == 0:
            tb = d.qpos[bq:bq + 2]
            print(f"[調べ] {t:5.2f} {mode:5s} 胴 {np.round(p_now, 2)} 速さ {v_now:.2f} 指令 {np.round(ctl.cmd, 2)} "
                  f"推定 {None if kf.x is None else np.round(kf.x[:2] - tb, 2)} 道筋 {None if st is None else np.round([st['speed']], 2)} "
                  f"本当 {np.round(tb, 2)} ボールまで {np.round(rot(-yaw, tb - p_now), 2)}", flush=True)

        # 首：ボールを見る。見えなければ探す
        if t - last_seen > 0.8:
            s_ = t - last_seen - 0.8
            neck_goal = np.array([1.2 * np.sin(3.0 * s_), 0.6 - 0.3 * np.cos(1.2 * s_)])
        elif kf.x is not None:
            need = np.array(vz.neck_ik(d, m, kf.ahead(t + 0.08)))
            neck_goal = np.array([np.clip(need[0], *vz.NECK_YAW_RANGE), np.clip(need[1], *vz.NECK_PITCH_RANGE)])
        else:
            neck_goal = neck
        neck = neck + np.clip(neck_goal - neck, -6.0 * CTRL_DT, 6.0 * CTRL_DT)

        # 動かす
        ctl.act_step(d)
        d.ctrl[a_yaw], d.ctrl[a_pitch] = neck
        for _ in range(n_sub):
            bv_prev = d.qvel[bv:bv + 2].copy()
            mujoco.mj_step(m, d)
            noslip(d)                                           # ボールは滑らない（t1.noslip_step。学習と同じ）
            on = pl.foot_load(m, d, ctl.feet) > 1.0
            if d.time > run_start + 1.0 and (touch_t is None or d.time < touch_t + 2.0):
                dbl_n += 1
                if on.all():
                    dbl_cur += m.opt.timestep
                    dbl_total += m.opt.timestep
                    dbl_max = max(dbl_max, dbl_cur)
                else:
                    dbl_cur = 0.0
            if first_body is None:
                bodies = ball_contacts(m, d, ball_geom)
                if bodies:
                    first_body = kick_foot if kick_foot in bodies else sorted(bodies)[0]
                    touch_t = d.time
                    log["_yaw_touch"] = ctl.yaw(d)
                    if st is not None or kf.x is not None:
                        log["_ball_touch_est"] = ball_at(0.0)
                    touch = dict(yaw=ctl.yaw(d), pos=d.qpos[bq:bq + 2].copy(), ball_speed_before=float(np.linalg.norm(bv_prev)),
                                 others=sorted(bodies - {kick_foot}),
                                 rel=rot(-ctl.yaw(d), d.qpos[bq:bq + 2] - d.xpos[ctl.trunk, :2]),
                                 est_err_cm=round(float(np.linalg.norm(kf.x[:2] - d.qpos[bq:bq + 2])) * 100, 1) if kf.x is not None else None,
                                 in_swing=round((d.time - k_start) / (k_end - k_start), 2) if k_start is not None else None)
            elif d.time - touch_t < 0.3:
                touch["others"] = sorted(set(touch["others"]) | (ball_contacts(m, d, ball_geom) - {kick_foot}))
        step += 1
        t = d.time
        yaw = ctl.yaw(d)
        hist.append((t, float(rot(-yaw, d.qvel[:2])[0])))
        if d.qpos[2] < 0.45:
            fell = True
        if k_start is not None and t >= k_start - 0.5 and (touch_t is None or t - touch_t <= 2.0) and step % 5 == 0:
            # 記録だけ：蹴る 1 歩の 0.5 秒前から当たって 2 秒後まで、0.1 秒ごとに [時刻, 向き（°）, 回る指令, 回る速さ, 前の指令]
            log.setdefault("yaw_trace", []).append([round(t, 2), round(float(np.degrees(yaw)), 1), round(float(ctl.cmd[2]), 2),
                                                    round(float(d.qvel[5]), 2), round(float(ctl.cmd[0]), 2)])
        if touch_t is not None and t - touch_t <= 2.0:
            R = d.xmat[ctl.trunk].reshape(3, 3)
            post_tilt = max(post_tilt, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
            post_yaw = max(post_yaw, abs(float(np.degrees((yaw - touch["yaw"] + np.pi) % (2 * np.pi) - np.pi))))
        if goal is not None and touch_t is not None and goal_res is None:
            # ボール全体がゴールライン（幅 POST_R × 2）を越えた時に、ゴールの中（横のネットの内側・上のネットの下）ならゴール。
            # ネットの外からは入れないので、ゴールの中にあればポストの間・クロスバーの下で越えている。ポストの内側に当たって
            # 曲がって入ったボールもゴールになる（issue #12。前は越えた所の横の位置を「ポストの内側 − 半径」と比べていて、外れにしていた）
            b3 = d.qpos[bq:bq + 3]
            if b3[0] >= goal["x"] + 2 * POST_R + t1.BALL_R:
                goal_res = bool(abs(b3[1] - goal.get("y", 0.0)) < GOAL_HALF + POST_R and b3[2] < GOAL_H + 2 * POST_R)
                goal_info = dict(goal_t=round(t - touch_t, 2), goal_y=round(float(b3[1]), 2), goal_z=round(float(b3[2]), 2))
            elif t - touch_t > 1.0 and np.linalg.norm(d.qvel[bv:bv + 3]) < 0.05:
                goal_res, goal_info = False, dict(goal_why="届かない")

        if video is not None and step % 2 == 0:
            cam.lookat[:] = [d.qpos[0] + 0.7, d.qpos[1], 0.45] if goal is None else [d.qpos[0] + 1.8, d.qpos[1], 0.6]
            view.update_scene(d, camera=cam)
            frame = Image.new("RGB", (1600, 900), (0, 0, 0))
            frame.paste(Image.fromarray(view.render()), (0, 0))
            face.update_scene(d, camera="face")
            le = vz.overlay_eye(seen["imgs"]["left_eye"], seen["det"]["left_eye"], "左目", fs).resize((320, 320 * vz.EYE_H // vz.EYE_W))
            re_ = vz.overlay_eye(seen["imgs"]["right_eye"], seen["det"]["right_eye"], "右目", fs).resize((320, 320 * vz.EYE_H // vz.EYE_W))
            frame.paste(le, (1280, 0))
            frame.paste(re_, (1280, 240))
            if goal is None:
                frame.paste(Image.fromarray(face.render()), (1280, 480))
            else:
                robot_tr.append(p_now.copy()); ball_tr.append(d.qpos[bq:bq + 2].copy())
                frame.paste(draw_topview(scn, goal, p_now, yaw, d.qpos[bq:bq + 2], robot_tr, ball_tr, font=fs), (1280, 480))
            dr = ImageDraw.Draw(frame)
            c_ = ctl.cmd
            ph_ = {"wait": "ボールを見て、転がる道筋を測る（走りながら）",
                   "run": f"出会う所へ走る（前 {c_[0]:.2f}・横 {c_[1]:+.2f} m/s・回る {c_[2]:+.2f} rad/s）",
                   "kick": (f"{'左' if side == 0 else '右'}足で蹴る 1 歩まで {max(k_start - t, 0):.2f} 秒" if k_start and t < k_start
                            else f"走りながら{'左' if side == 0 else '右'}足で蹴る"),
                   "after": "蹴った後も走り続ける"}[mode]
            dr.text((20, 728), f"{t:5.1f} 秒　{ph_}", fill=(255, 255, 255), font=fb)
            title = "段階 5：走りながら、転がってくるボールを体の正面へ蹴る" if goal is None else "シュート：横・斜めから来るボールを、走りながらゴールへ"
            dr.text((20, 774), f"{title}（{label}）", fill=(140, 220, 255), font=fs)
            if goal is not None:
                ang_ = come_angle(scn)
                dr.text((560, 870), f"ボールの来る向き：{'左' if ang_ > 0 else '右'}から {abs(ang_):.0f}°・出会う所で {scn['v_end']:.2f} m/s",
                        fill=(255, 230, 80), font=fs)
            if goal_res is not None:
                dr.text((1000, 774), "ゴール！" if goal_res else "外れ", fill=(255, 220, 80) if goal_res else (255, 90, 90), font=fb)
            if rolled and t < scn["t_roll"] + 1.0:
                dr.text((20, 870), "ボールを外から転がす", fill=(255, 220, 80), font=fs)
            dr.text((20, 806), f"胴の速さ {hist[-1][1]:.2f} m/s　ボールの速さ {np.linalg.norm(d.qvel[bv:bv + 2]):.2f} m/s",
                    fill=(255, 255, 255), font=fs)
            if first_body:
                dr.text((20, 838), f"当たった所：{first_body}", fill=(255, 255, 255), font=fs)
            st_ = "両足が空中" if not on.any() else ("両足が床" if on.all() else ("左足だけ" if on[0] else "右足だけ"))
            dr.text((1000, 728), st_, fill=(255, 220, 80) if not on.all() else (255, 90, 90), font=fb)
            video.append_data(np.asarray(frame))

        if goal is not None and touch_t is not None and goal_res is None and t - touch_t > 10.0:
            goal_res, goal_info = False, dict(goal_why="決まらない")
        if fell or (t_after is not None and t - t_after >= AFTER_RUN and (goal is None or goal_res is not None)) \
                or t > (16.0 if goal is None else 24.0):
            break

    log.pop("_yaw_touch", None)
    log.pop("_pred_mid", None)
    log.pop("_commit", None)
    log.pop("_pred_mid_m01", None)
    log.pop("_ball_touch_est", None)
    r = dict(log, fell=fell, touched=first_body)
    if touch_t is None:
        r.update(ok=False, why="当たらない" if mode != "wait" else "道筋が分からない")
        return r
    pre = [v for tt, v in hist if touch_t - 1.0 <= tt <= touch_t]
    bp = d.qpos[bq:bq + 2]
    disp = bp - touch["pos"]
    dist = float(np.linalg.norm(disp))
    ang = float(np.degrees((np.arctan2(disp[1], disp[0]) - touch["yaw"] + np.pi) % (2 * np.pi) - np.pi))
    r.update(touch_t=round(float(touch_t), 2), pre_v_min=round(float(min(pre)), 2), ball_speed_before=round(touch["ball_speed_before"], 2),
             others=touch["others"], est_err_cm=touch["est_err_cm"], in_swing=touch["in_swing"],
             rel_touch_cm=np.round(touch["rel"] * 100, 1).tolist(),
             dist=round(dist, 2), dir_deg=round(ang, 1), post_tilt_deg=round(post_tilt, 1), post_yaw_deg=round(post_yaw, 1),
             double_ratio=round(dbl_total / max(dbl_n * m.opt.timestep, 1e-6), 4), double_max_s=round(dbl_max, 3))
    if goal is not None:
        r.update(goal=bool(goal_res), shot_dist=round(float(goal["x"] - touch["pos"][0]), 2), **goal_info)
    checks = dict(foot=first_body == kick_foot and not touch["others"],
                  running=min(pre) >= 0.8 and touch["ball_speed_before"] >= 0.3,
                  ball=(dist >= 3.0 and abs(ang) <= 10.0) if goal is None else bool(goal_res),
                  stable=not fell and post_tilt <= 15.0 and post_yaw <= 15.0,
                  no_double=dbl_max <= 0.04 and r["double_ratio"] <= 0.01)
    r["checks"] = {k: bool(v) for k, v in checks.items()}
    r["ok"] = all(r["checks"].values())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="kick3")
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--kick", default="left", choices=["left", "right"])
    ap.add_argument("--random", type=int, default=12, help="場面の数")
    ap.add_argument("--seed", type=int, default=1, help="場面の乱数の種（1・2：調整用、3〜：確かめ用）")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="この番号の場面だけを動かす（動画を作る時など）")
    ap.add_argument("--mirror_scene", action="store_true", help="場面を左右反転する（左右の差を調べるため）")
    ap.add_argument("--phase0", type=float, default=0.0, help="足の時間割の最初の位相（0：左足から、0.5：右足から）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or ROOT / "out" / f"play_{args.name}")
    out.mkdir(parents=True, exist_ok=True)
    policy, cfg, _ = pl.load(args.name, args.params)
    side = 0 if args.kick == "left" else 1
    rng = np.random.default_rng(args.seed)
    res = []
    for i in range(args.random):
        scn = scenario(rng)
        if args.only is not None and i not in args.only:
            continue
        if args.mirror_scene:
            scn["b0"], scn["aim"] = (scn["b0"][0], -scn["b0"][1]), (scn["aim"][0], -scn["aim"][1])
        wr = video_writer(out / f"play_s{args.seed}_{i:02d}_{args.kick}{'_mirror' if args.mirror_scene else ''}.webm", fps=25) if args.video else None
        r = run(scn, policy, cfg, side, wr, label=f"{args.name}・{'左' if side == 0 else '右'}足・種 {args.seed} の {i + 1}",
                phase0=args.phase0)
        if wr is not None:
            wr.close()
        r.update(scene=i, seed=args.seed, b0=np.round(scn["b0"], 2).tolist(), aim=np.round(scn["aim"], 2).tolist(),
                 v_end=round(scn["v_end"], 2))
        res.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    summ = dict(n=len(res), ok=sum(r["ok"] for r in res))
    for k in ("foot", "running", "ball", "stable", "no_double"):
        summ[k] = sum(bool(r.get("checks", {}).get(k)) for r in res)
    dirs = [r["dir_deg"] for r in res if r.get("checks", {}).get("foot")]
    summ.update(dir_mean=round(float(np.mean(dirs)), 1) if dirs else None, dir_std=round(float(np.std(dirs)), 1) if dirs else None)
    print(json.dumps(dict(kick=args.kick, seed=args.seed, **summ), ensure_ascii=False))
    json.dump(dict(results=res, summary=summ), open(out / f"results_s{args.seed}_{args.kick}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
