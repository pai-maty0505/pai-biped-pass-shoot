"""目（ステレオカメラ）でボールを見つけて位置を測り、なめらかにし、転がる道筋を予測する。首でボールを目で追う。

soccer（pai-claude-maty0505/soccer）の scripts/track_ball.py の Eyes・BallFilter・neck_ik と、scripts/kick_ball.py の
RollPredictor を写したもの（目の付け方も同じ：頭の顔の前面に左右 64 mm、縦の視野 60°、640 × 480）。
"""
import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw

EYE_BASELINE = 0.064
EYE_POS = np.array([0.078, 0.0, 0.10])        # 頭（H2）の座標で、前へ 7.8 cm・上へ 10 cm
EYE_FOVY = 60.0
# 解像度：ZED の 2K モード（片目 2208 × 1242）にした（11/04。それまでは 640 × 480）。EYE_RES=640x480 で前と同じ
EYE_W, EYE_H = (int(x) for x in __import__("os").environ.get("EYE_RES", "2208x1242").split("x"))
HEAD = "H2"
NECK_YAW_RANGE = (-1.57, 1.57)
NECK_PITCH_RANGE = (-0.35, 1.22)
ROLL_DECEL = 0.643 if __import__("os").environ.get("BALL_SHELL", "1") == "1" else 0.76   # t1.ROLL_DECEL と同じ（ボールは中が空の球。11/04）


def add_eyes(spec):
    """頭に左右の目（カメラ）を付ける。"""
    head = spec.body(HEAD)
    for name, sy in (("left_eye", 1), ("right_eye", -1)):
        p = EYE_POS + np.array([0, sy * EYE_BASELINE / 2, 0])
        head.add_camera(name=name, pos=p.tolist(), xyaxes=[0, -1, 0, 0, 0, 1], fovy=EYE_FOVY)   # 頭の +x を見る
        head.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.012, 0.004, 0], pos=(p + [0.002, 0, 0]).tolist(),
                      quat=[0.7071, 0, 0.7071, 0], rgba=[0.05, 0.05, 0.08, 1], contype=0, conaffinity=0, group=2,
                      density=0)


class Eyes:
    """ステレオカメラ：ボールを見つけて、画像の位置と、部屋の座標の位置を返す。"""

    def __init__(self, m):
        self.m = m
        self.r = mujoco.Renderer(m, EYE_H, EYE_W)
        self.cam = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("left_eye", "right_eye")}
        self.f = (EYE_H / 2) / np.tan(np.radians(EYE_FOVY) / 2)
        self.ball_r = float(m.geom_size[m.geom("ball_geom").id][0])
        self.cx, self.cy = EYE_W / 2, EYE_H / 2

    def close(self):
        """絵を描く資源を、場面の終わりに決まった順で放す。GC に任せると、先に GL の文脈が消えて、描く物だけが後で別の目の文脈の中で
        消され、その目はその場面の間ずっとボールが見えなくなった（同じプログラムの 2 場面目以降でまれに。11/07）。"""
        r = self.r
        if r._gl_context:
            r._gl_context.make_current()
            r._mjr_context.free()
            r._mjr_context = None
        r.close()

    def look(self, d):
        imgs = {}
        for n in ("left_eye", "right_eye"):
            self.r.update_scene(d, camera=n)
            imgs[n] = self.r.render().copy()
        det = {n: self.find_ball(imgs[n]) for n in imgs}
        out = {"imgs": imgs, "det": det, "pos": None, "ray": None}
        dl, dr = det["left_eye"], det["right_eye"]
        if dl is None and dr is None:
            return out
        c = self.cam["left_eye"]
        R = d.cam_xmat[c].reshape(3, 3)
        if dl is not None and dr is not None:
            u, v = 0.5 * (dl[0] + dr[0]), 0.5 * (dl[1] + dr[1])
        else:
            u, v = (dl or dr)[:2]
        ray = R @ np.array([(u - self.cx) / self.f, -(v - self.cy) / self.f, -1.0])
        out["ray"] = ray / np.linalg.norm(ray)
        # 床の上を転がるボール：目からボールへの向きの線と、高さ BALL_R の面との交点（片目ずつ求めて平均）。
        # 向きは画素の細かい単位まで測れるので、遠くでは視差より正確（10 m 先で、視差は 2〜3 画素しかない）
        gs = []
        for n, dt in (("left_eye", dl), ("right_eye", dr)):
            if dt is None:
                continue
            cn = self.cam[n]
            Rn = d.cam_xmat[cn].reshape(3, 3)
            rn = Rn @ np.array([(dt[0] - self.cx) / self.f, -(dt[1] - self.cy) / self.f, -1.0])
            if rn[2] < -1e-3:
                lam = (self.ball_r - d.cam_xpos[cn][2]) / rn[2]
                gs.append(d.cam_xpos[cn] + lam * rn)
        if gs:
            out["pos_ground"] = np.mean(gs, axis=0)
        if dl is None or dr is None:
            return out
        if dl is not None and dr is not None:
            disp = dl[0] - dr[0]
            if disp >= 0.5:
                Z = self.f * EYE_BASELINE / disp
                p_cam = np.array([(dl[0] - self.cx) * Z / self.f, -(0.5 * (dl[1] + dr[1]) - self.cy) * Z / self.f, -Z])
                out["pos"] = d.cam_xpos[c] + R @ p_cam
        return drop_partial(out, d.cam_xpos[c], self.f, self.ball_r)

    @staticmethod
    def find_ball(img):
        """橙色の画素の一番大きい塊を、ボールとする（輪郭の内側を塗りつぶしてから中心を出す）。"""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (3, 110, 70), (32, 255, 255))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)
        mo = cv2.moments(filled, binaryImage=True)
        if mo["m00"] < 12:
            return None
        # 画素の番号 i の中心は、画像の座標では i + 0.5（cx = EYE_W / 2 が画像の真ん中）。これを足さないと、向きの線が半画素上を通り、
        # 床との交点が遠くへずれた（6 m 先で +4 cm、12 m 先で +18 cm。転がる速さも 2〜3 % 速く見えた。issue #12）
        return mo["m10"] / mo["m00"] + 0.5, mo["m01"] / mo["m00"] + 0.5, float(np.sqrt(mo["m00"] / np.pi))


PARTIAL = 0.8                                 # 見えたボールの半径が、距離から見込む半径のこれより小さい（一部が隠れている）時は、位置を測らない


def drop_partial(out, eye_p, f, ball_r):
    """一部が隠れたボール（脚の陰など）は、塊の中心がずれて位置を大きく間違える（soccer #21 の 12。受け手の観測の 1.7 %、
    誤差 中央 11 cm）。見えた半径が、測った距離から見込む半径の PARTIAL 倍より小さければ、位置（pos・pos_ground）を捨てる
    （向き ray は首で追うために残す）。"""
    rs = [dt[2] for dt in out["det"].values() if dt is not None]
    z = out.get("pos_ground") if out.get("pos_ground") is not None else out.get("pos")
    if not rs or z is None:
        return out
    r_exp = f * ball_r / max(float(np.linalg.norm(np.asarray(z) - eye_p)), 0.3)
    if max(rs) < PARTIAL * r_exp:
        out["partial"] = True
        out.pop("pos_ground", None)
        out["pos"] = None
    return out


class BallFilter:
    """等速で動くと見なすカルマンフィルタ（位置・速さ）。"""

    def __init__(self):
        self.x, self.P, self.t = None, np.eye(6), None

    def predict(self, t):
        if self.x is None:
            return
        dt = t - self.t
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        G = np.vstack([np.eye(3) * dt ** 2 / 2, np.eye(3) * dt])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * 4.0 ** 2
        self.t = t

    def update(self, t, z, dist):
        if self.x is None:
            self.x = np.concatenate([z, np.zeros(3)])
            self.P = np.diag([0.05, 0.05, 0.05, 1, 1, 1]) ** 2
            self.t = t
            return
        self.predict(t)
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        sig = 0.005 + 0.004 * (480 / EYE_H) * dist ** 2    # 遠いほど視差の誤差で距離がぶれる（画素が細かいほど小さい。480 画素で 0.004）
        S = H @ self.P @ H.T + np.eye(3) * sig ** 2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P

    def ahead(self, t):
        return self.x[:3] + self.x[3:] * (t - self.t)


SLIDE_MU = 0.8                                # ボールと床の滑る摩擦（t1.py のボールの摩擦）
SPIN_GAIN = 1.5 if __import__("os").environ.get("BALL_SHELL", "1") == "1" else 2.5   # 滑る間、回る速さ（× 半径）が増える割合（÷ μg）：
                                              # 中が空の球は 1 ÷ 慣性の係数 2/3 ＝ 1.5、詰まった球は 2.5


class KickedBallKF:
    """蹴ったボールの物理を入れたカルマンフィルタ（拡張カルマンフィルタ）。状態は 床の上の位置（2）・速度（2）・回る速さ × 半径 w。
    予測：進む速さ v が w より大きい間は**滑る**（v は毎秒 μg ＝ 7.85 m/s² で減り、w は 1.5 μg で増える）。v と w がそろうと
    **転がる**（両方とも毎秒 ROLL_DECEL ＝ 0.643 m/s² で減る）。回転なしで蹴ると、速さが 3/5 になった所で転がり始める。
    観測：目で測ったボールの位置（2）。向きと速さは、予測と観測の両方から見定める。"""

    DT = 0.005                                    # 予測の刻み（秒）

    def __init__(self):
        self.x, self.P, self.t, self.n_obs = None, None, None, 0

    @staticmethod
    def step(x, dt):
        p, v, w = x[:2], x[2:4], x[4]
        sp = float(np.linalg.norm(v))
        if sp < 0.05:                              # ほとんど止まっている：一定の速さと見なす（減速の式は向きが決まらず、速度を見定められない）
            return np.concatenate([p + v * dt, v, [w]])
        u = v / sp
        g = 9.81
        if sp > w + 1e-3:                          # 滑る
            a_v, a_w = SLIDE_MU * g, -SPIN_GAIN * SLIDE_MU * g
            sp2, w2 = max(sp - a_v * dt, 0.0), w - a_w * dt
            if w2 >= sp2:                          # この刻みの中でそろう：そろった速さで転がり始める
                sp2 = w2 = (SPIN_GAIN * sp + w) / (SPIN_GAIN + 1.0)
        else:                                      # 転がる
            sp2 = max(sp - ROLL_DECEL * dt, 0.0)
            w2 = sp2
        return np.concatenate([p + u * 0.5 * (sp + sp2) * dt, u * sp2, [w2]])

    def _propagate(self, dt):
        n = max(int(np.ceil(dt / self.DT)), 1)
        h = dt / n
        for _ in range(n):
            x0 = self.x
            F = np.zeros((5, 5))
            fx = self.step(x0, h)
            for i in range(5):                     # ヤコビ行列は数値で
                e = np.zeros(5); e[i] = 1e-4
                F[:, i] = (self.step(x0 + e, h) - fx) / 1e-4
            self.x = fx
            qa = self.Q_SLIDE if np.linalg.norm(x0[2:4]) > x0[4] + 0.05 else self.Q_ROLL
            q = np.array([0.0, 0.0, 1.0, 1.0, 1.0]) * (qa ** 2) * h
            self.P = F @ self.P @ F.T + np.diag(q)

    Q_SLIDE, Q_ROLL = 2.0, 0.1                    # 物理の式に入らない揺れ（m/s²）。滑る間は大きく（シミュレーションでは滑りがゆっくり消える）、
                                                  # 転がる間は小さく（転がりの減速は式とよく合う）

    def start(self, t, p, v, w, sig_p=0.05, sig_v=0.5, sig_w=0.5):
        """前もって分かっている道筋（味方が伝えた予定など）で始める。"""
        self.x = np.array([p[0], p[1], v[0], v[1], w], dtype=float)
        self.P = np.diag([sig_p, sig_p, sig_v, sig_v, sig_w]) ** 2
        self.t, self.n_obs = t, 0

    def predict(self, t):
        if self.x is not None and t > self.t:
            self._propagate(t - self.t)
            self.t = t

    def update(self, t, z, sig, spin_known=None):
        """観測 z（床の上の位置）。初めての観測なら、そこで止まって（または spin_known の回り方で）いると見なして始める。"""
        z = np.asarray(z[:2], dtype=float)
        if self.x is None:
            self.start(t, z, np.zeros(2), 0.0, sig_p=sig, sig_v=3.0, sig_w=3.0)
            self.n_obs = 1
            return
        if t < self.t:                             # 古い観測（遅れて届いた）は、その時刻へ戻せないので使わない
            return
        self.predict(t)
        H = np.zeros((2, 5)); H[0, 0] = H[1, 1] = 1.0
        S = H @ self.P @ H.T + np.eye(2) * sig ** 2
        if not (np.all(np.isfinite(self.x)) and np.all(np.isfinite(S))) or abs(np.linalg.det(S)) < 1e-12:
            # 見定めが壊れた（数が大きくなりすぎた）：この観測から始め直す
            self.start(t, z, np.zeros(2), 0.0, sig_p=sig, sig_v=3.0, sig_w=3.0)
            self.n_obs = 1
            return
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.x[4] = max(self.x[4], 0.0)
        self.P = (np.eye(5) - K @ H) @ self.P
        self.n_obs += 1

    def ahead(self, tt):
        """今の見定めから tt 秒後の位置と速度（予測だけ）。"""
        x = self.x.copy()
        n = max(int(np.ceil(max(tt, 0.0) / 0.01)), 0)
        for _ in range(n):
            x = self.step(x, tt / n)
        return x[:2].copy(), x[2:4].copy()

    def at(self, t_abs):
        """時刻 t_abs の位置と速度（見定めを動かさずに予測だけ）。"""
        return self.ahead(t_abs - self.t)

    def sliding(self):
        return self.x is not None and np.linalg.norm(self.x[2:4]) > self.x[4] + 0.05

    def speed_dir(self):
        v = self.x[2:4]
        return float(np.linalg.norm(v)), float(np.degrees(np.arctan2(v[1], v[0])))


class RollPredictor:
    """転がるボールの予測：進む向きはそのまま、速さは一定の減速 ROLL_DECEL で落ちていくと見なす。
    今の位置と速さは、直近 window 秒の目の測った位置に p(t) = p0 + v t − ½ a v̂ t² を当てはめて求める。"""

    def __init__(self, window=0.8):
        self.window, self.hist = window, []

    def add(self, t, p):
        self.hist.append((t, np.array(p[:2])))
        while self.hist and self.hist[0][0] < t - self.window:
            self.hist.pop(0)

    def fit(self, t_now):
        if len(self.hist) < 6:
            return None
        ts = np.array([h[0] for h in self.hist]) - t_now
        ps = np.array([h[1] for h in self.hist])
        X = np.stack([np.ones_like(ts), ts], axis=1)
        sol = np.linalg.lstsq(X, ps, rcond=None)[0]
        v = sol[1]
        if np.linalg.norm(v) > 0.05:
            vh = v / np.linalg.norm(v)
            ps2 = ps + 0.5 * ROLL_DECEL * vh[None, :] * (ts ** 2)[:, None]
            sol = np.linalg.lstsq(X, ps2, rcond=None)[0]
        return dict(p=sol[0], v=sol[1], speed=float(np.linalg.norm(sol[1])))

    @staticmethod
    def at(st, t):
        """t 秒後の位置。"""
        sp = st["speed"]
        if sp < 1e-6:
            return st["p"].copy()
        tt = min(t, sp / ROLL_DECEL)
        return st["p"] + st["v"] / sp * (sp * tt - 0.5 * ROLL_DECEL * tt ** 2)

    @staticmethod
    def vel(st, t):
        sp = st["speed"]
        if sp < 1e-6:
            return np.zeros(2)
        return st["v"] / sp * max(sp - ROLL_DECEL * t, 0.0)


def neck_ik(d, m, p):
    """部屋の座標の点 p を、両目の真ん中の視線が通るような首の角度（左右 ψ・上下 θ）。限りでは切らない。"""
    tb = m.body("Trunk").id
    h1, h2 = m.body("H1").id, m.body(HEAD).id
    q = d.xmat[tb].reshape(3, 3).T @ (p - d.xpos[tb]) - m.body_pos[h1]   # 首の左右の軸から見た点（胴の座標）
    psi = np.arctan2(q[1], q[0])
    r = np.hypot(q[0], q[1])
    qz = q[2] - m.body_pos[h2][2]
    rho = np.hypot(r, qz)
    theta = np.arcsin(np.clip(EYE_POS[2] / rho, -1, 1)) - np.arctan2(qz, r)
    return psi, theta


def overlay_eye(img, det, label, font):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    w, h = im.size
    dr.line([(w / 2 - 14, h / 2), (w / 2 + 14, h / 2)], fill=(255, 255, 255), width=2)
    dr.line([(w / 2, h / 2 - 14), (w / 2, h / 2 + 14)], fill=(255, 255, 255), width=2)
    if det is not None:
        u, v, rr = det
        rr = max(rr, 6)
        dr.ellipse([u - rr - 4, v - rr - 4, u + rr + 4, v + rr + 4], outline=(0, 230, 255), width=3)
    dr.rectangle([0, 0, w, 34], fill=(0, 0, 0))
    dr.text((8, 2), label, fill=(255, 255, 255), font=font)
    return im
