"""Booster T1 の体のモデル（左右ぴったり対称にしたもの）と、左右反転のしくみ。

- build_model：mujoco_menagerie の T1 を読み、右半身を鏡に映した値と左半身の値の平均を両側に入れて、左右対称にする
  （部品の位置・向き・重さ・重心・慣性、当たり判定の形、関節の範囲）。真ん中の部品（胴・首・腰）も、それ自身で対称にする。
  関節の強さは Booster の実機の設定。当たり判定は足の裏の箱と床だけ（leg_ball なら太もも・すねの円柱とボールも）
- 左右反転：体の左右（y）を反転すると、関節は左右を入れ替え、横に倒す（roll）・ひねる（yaw）関節は符号も変わる。
  T1 は左右の関節の軸の向きが同じ（左の roll も右の roll も +x）なので、この規則がそのまま使える
"""

import os
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
T1_XML = ROOT / "third_party" / "booster_t1" / "scene.xml"
N_ACT = 21                                    # 腕 8 ＋ 腰 1 ＋ 脚 12（アクチュエータの 2〜22 番）
ACT0 = 2                                      # 方策が動かす最初のアクチュエータ（0・1 は首）
TOE = 0.1215                                  # 足の部品の原点から、足先の前の面まで
FOOT_Y = 0.106                                # 股関節の横の位置（胴の中心から）
BALL_R = 0.11
BALL_MASS = 0.43
ROLL_FRICTION = 0.012                         # 転がりの摩擦。約 0.76 m/s² で減速（soccer と同じ）
# ボールの慣性：本物のサッカーボールと同じく中が空の球（2/3 × 重さ × 半径²）にする（biped-pass-shoot 11/04 に決めた。
# それまでは中まで詰まった球（2/5）だった）。BALL_SHELL=0 で前と同じ
BALL_SHELL = os.environ.get("BALL_SHELL", "1") == "1"
ROLL_DECEL = 0.643 if BALL_SHELL else 0.76     # 転がりの減速（m/s²）。測った値：中が空 0.643、詰まった 0.764
                                              # （式 転がりの摩擦 × 重力 ÷（半径 ×（1 ＋ 慣性の係数））の 0.642・0.764 と合う）
KICK_ROLL_RATIO = 0.6 if BALL_SHELL else 5 / 7  # 回転なしで蹴り出したボールが、滑りが止まって転がり始める時の速さの割合（1 ÷（1 ＋ 慣性の係数））
# ボールは跳ねず、滑らない（biped-pass-shoot 11/05 に決めた。ゲームとして単純にするため、本物とは違う）：ボールはいつも床の上にあり、
# 物理の 1 回（0.002 秒）ごとに、速さを ROLL_DECEL だけ減らし、
# 回転を転がる速さに合わせる（滑り摩擦は無視し、転がり摩擦だけ。soccer #21 の 8・10 と同じく式で決める）。
# MuJoCo の接触では、回転なしで蹴り出したボールは約 0.5〜1 秒滑り、滑る時の減速は 3〜4 m/s²（μg = 7.85 の半分）で、速さの約 45 % を
# 失った。回転を合わせるだけだと、転がりの減速が 0.46〜0.53 m/s² に下がった（転がり摩擦の効きが一部消える）ので、速さも式で決める。
# 足などに当たって速さが NOSLIP_TOL より大きく変わった時は、物理の速さをそのまま使う（蹴る・止める）。制御の 1 回（0.02 秒）ごとに直すと、
# 足から離れた直後の 0.02 秒は滑り、速さを 0.16〜0.27 m/s 失った。
# 学習（run_kick_env）と場面（pass_play・eval_kick・play）の両方で同じにする。BALL_NOSLIP=0 で前と同じ
BALL_NOSLIP = os.environ.get("BALL_NOSLIP", "1") == "1"
NOSLIP_TOL = 0.01                             # 物理の 1 回でこれより速さが変わったら、何かに当たったとみなす（m/s。5 m/s²。滑りの 3〜4 m/s² より大きい）
NOSLIP_DT = 0.002                             # 物理の 1 回の時間（学習・場面とも）
if BALL_NOSLIP:
    KICK_ROLL_RATIO = 1.0


def quat_mat(q, xp=np):
    """四元数（w, x, y, z）→ 回転の行列。xp は numpy か jax.numpy。"""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return xp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def noslip_step(qpos, qvel, v_ref, bq, bv, xp=np):
    """物理の 1 回の後のボールを直す。v_ref：前の回に決めたボールの水平の速さ。戻り値：(直した qpos, 直した qvel, 次の v_ref)。
    ボールは跳ねない（11/05 に決めた。ゲームとして単純にするため。本物とは違う）：中心の高さをいつも BALL_R にし、上下の速さを 0 にする。
    自由な関節の回る速さは、ボールの体の向きで表す（MuJoCo の決まり）ので、世界の向きで決めてから直す。"""
    v = qvel[bv:bv + 2]
    s_ref = xp.sqrt(xp.sum(v_ref ** 2))
    v_exp = v_ref * (xp.maximum(s_ref - ROLL_DECEL * NOSLIP_DT, 0.0) / xp.maximum(s_ref, 1e-9))
    free = xp.sqrt(xp.sum((v - v_exp) ** 2)) < NOSLIP_TOL
    v_new = xp.where(free, v_exp, v)
    R = quat_mat(qpos[bq + 3:bq + 7], xp)
    w_world = R @ qvel[bv + 3:bv + 6]
    w_loc = R.T @ xp.array([-v_new[1] / BALL_R, v_new[0] / BALL_R, w_world[2]])
    if xp is np:
        qp, qv = qpos.copy(), qvel.copy()
        qp[bq + 2] = BALL_R
        qv[bv:bv + 2] = v_new
        qv[bv + 2] = 0.0
        qv[bv + 3:bv + 6] = w_loc
        return qp, qv, v_new.copy()
    qp = qpos.at[bq + 2].set(BALL_R)
    qv = qvel.at[bv:bv + 2].set(v_new).at[bv + 2].set(0.0).at[bv + 3:bv + 6].set(w_loc)
    return qp, qv, v_new


class BallNoSlip:
    """MuJoCo（CPU）の場面用：物理の 1 回（mj_step）ごとに呼ぶ（BALL_NOSLIP の時だけ働く）。"""

    def __init__(self, m):
        j = m.joint("ball_free").id
        self.bq, self.bv = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        self.v_ref = np.zeros(2)

    def __call__(self, d):
        if not BALL_NOSLIP:
            return
        d.qpos[:], d.qvel[:], self.v_ref = noslip_step(d.qpos, d.qvel, self.v_ref, self.bq, self.bv)


LEG_BODIES = ("Hip_Yaw_Left", "Shank_Left", "Hip_Yaw_Right", "Shank_Right")
FEET = ("left_foot_link", "right_foot_link")

S = np.diag([1.0, -1.0, 1.0])                 # 左右（y）の反転


def partner(name):
    """左右の相手の名前（真ん中の部品はそのまま）。"""
    for a, b in (("Left", "Right"), ("left", "right"), ("AL", "AR")):
        if a in name:
            return name.replace(a, b)
        if b in name:
            return name.replace(b, a)
    return name


def flips(name):
    """左右反転で符号が変わる関節（横に倒す・ひねる）。"""
    return any(k in name.lower() for k in ("roll", "yaw", "waist"))      # 首は AAHead_yaw（小文字）


def gains():
    out = {}
    for n in ("AAHead_yaw", "Head_pitch"):
        out[n] = (20.0, 0.2)
    for s in ("Left", "Right"):
        for j in ("Shoulder_Pitch", "Shoulder_Roll", "Elbow_Pitch", "Elbow_Yaw"):
            out[f"{s}_{j}"] = (20.0, 0.5)
        for j in ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch"):
            out[f"{s}_{j}"] = (200.0, 5.0)
        for j in ("Ankle_Pitch", "Ankle_Roll"):
            out[f"{s}_{j}"] = (50.0, 1.0)
    out["Waist"] = (200.0, 5.0)
    return out


# ---------------------------------------------------------------- 左右対称にする
def _quat_mirror(q):
    """部品の向き（四元数 w x y z）を左右反転：回転行列 R → S R S。"""
    return np.array([q[0], -q[1], q[2], -q[3]])


def _quat_avg(a, b):
    if np.dot(a, b) < 0:
        b = -b
    q = a + b
    return q / np.linalg.norm(q)


def _full_inertia(mass_inertia, iquat):
    """主慣性と向き → 部品の座標の慣性行列。"""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, iquat)
    R = R.reshape(3, 3)
    return R @ np.diag(mass_inertia) @ R.T


def _principal(I):
    """慣性行列 → 主慣性と向き（四元数）。"""
    w, V = np.linalg.eigh((I + I.T) / 2)
    if np.linalg.det(V) < 0:
        V[:, 0] = -V[:, 0]
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, V.flatten())
    return w, q


def symmetrize(spec, m):
    """コンパイル済みの元のモデル m の値から、spec の部品・当たり判定・関節を左右対称にする。"""
    done = set()
    for b in range(1, m.nbody):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        if name in done:
            continue
        pn = partner(name)
        p = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pn)
        pos, quat = m.body_pos[b].copy(), m.body_quat[b].copy()
        ipos, I = m.body_ipos[b].copy(), _full_inertia(m.body_inertia[b], m.body_iquat[b])
        mass = m.body_mass[b]
        # 相手（真ん中なら自分）を鏡に映した値と平均する
        pos = (pos + S @ m.body_pos[p]) / 2
        quat = _quat_avg(quat, _quat_mirror(m.body_quat[p]))
        ipos = (ipos + S @ m.body_ipos[p]) / 2
        I = (I + S @ _full_inertia(m.body_inertia[p], m.body_iquat[p]) @ S) / 2
        mass = (mass + m.body_mass[p]) / 2
        for nm, sign in ((name, False), (pn, True)) if pn != name else ((name, False),):
            sb = spec.body(nm)
            M = S if sign else np.eye(3)
            sb.pos = M @ pos
            sb.quat = _quat_mirror(quat) if sign else quat
            sb.ipos = M @ ipos
            sb.inertia, sb.iquat = _principal(M @ I @ M)
            sb.mass = mass
            sb.explicitinertial = True
            done.add(nm)
        # 当たり判定に使う形（足の裏の箱・すねの円柱）：同じ並びのものを対にする
        gb = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        gp = [g for g in range(m.ngeom) if m.geom_bodyid[g] == p]
        sgb = [g for g in spec.body(name).geoms]
        sgp = [g for g in spec.body(pn).geoms]
        for i, (g, h) in enumerate(zip(gb, gp)):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                continue
            gpos = (m.geom_pos[g] + S @ m.geom_pos[h]) / 2
            gq = _quat_avg(m.geom_quat[g].copy(), _quat_mirror(m.geom_quat[h]))
            gs = (m.geom_size[g] + m.geom_size[h]) / 2
            sgb[i].pos, sgb[i].quat, sgb[i].size = gpos, gq, gs
            if pn != name:
                sgp[i].pos, sgp[i].quat, sgp[i].size = S @ gpos, _quat_mirror(gq), gs
    # 関節の範囲：相手の範囲を（符号が変わる関節なら反転して）平均する
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        pj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, partner(name))
        lo, hi = m.jnt_range[pj]
        mr = (-hi, -lo) if flips(name) else (lo, hi)
        spec.joint(name).range = ((m.jnt_range[j][0] + mr[0]) / 2, (m.jnt_range[j][1] + mr[1]) / 2)


def build_model(ball=False, leg_ball=False, symmetric=True):
    """学習の環境の体（＋ ボール）。ball：5 号球を置く（使わない時は遠くに置く）。
    leg_ball：太もも・すねの円柱とボールも当たる。symmetric：左右対称にする。"""
    return compile_spec(build_spec(ball, leg_ball, symmetric))


def build_spec(ball=False, leg_ball=False, symmetric=True):
    """build_model の、コンパイルする前のもの（本番の場面で目などを足すため）。"""
    spec = mujoco.MjSpec.from_file(str(T1_XML))
    spec.meshdir = str(T1_XML.parent / "assets")
    if symmetric:
        orig = mujoco.MjModel.from_xml_path(str(T1_XML))
        symmetrize(spec, orig)
    for g in spec.geoms:                                         # 当たり判定は足の裏の箱と床だけ
        if g.name == "floor":
            continue
        body = g.parent.name if g.parent is not None else ""
        if body in FEET and g.type == mujoco.mjtGeom.mjGEOM_BOX:
            g.contype, g.conaffinity = 1, 1
            g.condim = 3
            g.friction = [0.4, 0.005, 0.0001]
        elif leg_ball and body in LEG_BODIES and g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            g.contype, g.conaffinity = 2, 0                      # ボール（受ける側 2）とだけ当たる
            g.condim = 3
        else:
            g.contype, g.conaffinity = 0, 0
    if ball:
        b = spec.worldbody.add_body(name="ball", pos=[0.0, 100.0, BALL_R])
        b.add_freejoint(name="ball_free")
        b.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_MASS,
                   rgba=[1.0, 0.45, 0.05, 1], condim=6, friction=[0.8, 0.005, ROLL_FRICTION],
                   solref=[0.03, 0.07], priority=1, conaffinity=3 if leg_ball else 1,
                   typeinertia=mujoco.mjtGeomInertia.mjINERTIA_SHELL if BALL_SHELL else mujoco.mjtGeomInertia.mjINERTIA_VOLUME)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    for k in list(spec.keys):
        spec.delete(k)
    return spec


def compile_spec(spec):
    """コンパイルして、関節の強さを Booster の実機の設定にする。"""
    m = spec.compile()
    gk = gains()
    for a in range(m.nu):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        kp, kv = gk[name if name in gk else name.split("_", 1)[1]]   # 2 台目は名前に前置き（b_）がつく（パスの場面）
        m.actuator_gainprm[a, 0] = kp
        m.actuator_biasprm[a, 1] = -kp
        m.actuator_biasprm[a, 2] = -kv
    return m


def home_qpos(symmetric=True):
    """立つ姿勢（menagerie の home）。symmetric なら、左右の関節の角度を平均して対称にする。"""
    orig = mujoco.MjModel.from_xml_path(str(T1_XML))
    q = orig.key_qpos[mujoco.mj_name2id(orig, mujoco.mjtObj.mjOBJ_KEY, "home")].copy()
    if symmetric:
        perm, sign = joint_mirror(orig)
        j = q[7:7 + orig.nu].copy()
        q[7:7 + orig.nu] = (j + sign * j[perm]) / 2
        q[1] = 0.0
        q[3:7] = [1.0, 0.0, 0.0, 0.0]
    return q


# ---------------------------------------------------------------- 左右反転の対応
def joint_mirror(m):
    """アクチュエータ（＝関節）の並びでの左右反転：反転後の i 番目 = sign[i] × 元の perm[i] 番目。"""
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(m.nu)]
    perm = np.array([names.index(partner(n)) for n in names])
    sign = np.array([-1.0 if flips(n) else 1.0 for n in names])
    return perm, sign


def act_mirror(m):
    """方策が動かす 21 関節の並びでの左右反転（perm は 0〜20）。"""
    perm, sign = joint_mirror(m)
    idx = np.arange(ACT0, ACT0 + N_ACT)
    return perm[idx] - ACT0, sign[idx]


def mirror_qpos(m, q):
    """体の状態（浮いている胴 7 ＋ 関節 nu）を左右反転する。ボールなどの後ろの値は（あれば）位置だけ反転する。"""
    perm, sign = joint_mirror(m)
    out = np.array(q, dtype=float).copy()
    out[1] = -q[1]
    out[3:7] = _quat_mirror(q[3:7])
    out[7:7 + m.nu] = sign * np.asarray(q)[7:7 + m.nu][perm]
    return out


def mirror_qvel(m, v):
    perm, sign = joint_mirror(m)
    out = np.array(v, dtype=float).copy()
    out[1] = -v[1]
    out[3], out[5] = -v[3], -v[5]                          # 回る速さ（軸性ベクトル）：x・z が反転
    out[6:6 + m.nu] = sign * np.asarray(v)[6:6 + m.nu][perm]
    return out
