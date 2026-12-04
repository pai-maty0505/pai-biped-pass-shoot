"""段階 2〜4：走る勢いのまま、止まらずにボールを蹴る強化学習の環境（T1、左右対称の体と方策）。

段階 1 の走る環境（run_env.Run）に、ボールと「蹴る予定」を足したもの。soccer の段階 10・11（scripts/rl/run_kick_env.py）を
元にし、次を変えた。
- 走り方：段階 1 と同じく、蹴る時も床に着いている割合は DUTY（両足が同時に床に着かない）
- 狙う向き：**当たる時の胴の正面**。方策に狙う向きを渡さない。ボールの向きのずれは、当たった瞬間の胴の向きから測る
- 当たった瞬間の**足先とボールの中心の横のずれ**（胴の向きに直角）を、直接報酬にする（soccer で、向きのずれはほぼこれで決まった）
- 蹴る足は左右半々。方策は左右対称（sym_net.py）なので、左足の蹴りと右足の蹴りは鏡写しになる
- 蹴った後の安定（段階 4）：当たった後 POST 秒の、胴の傾き・回転・向きの変わり方に罰を足せる（post_* の重み）

蹴る予定：ときどき、どちらの足で蹴るかを決め、その足が次に振られる（kick_lead 秒以上先の）1 歩を「蹴る 1 歩」にする。
ボール：止まったボールは蹴る 1 歩の place_lead 秒前に、振る足先が通るあたりに置く。転がるボールは、蹴る 1 歩の真ん中の時刻に
そこを ball_v の速さで通るように、roll_t 秒前に、正面から ±ball_come の向きから転がす（置くのは学習の時だけ）。
方策に渡すもの：走る時の観測 ＋ 予定があるか・蹴る足（2）・蹴る 1 歩が始まるまでの時間・その最中か・
蹴る 1 歩の真ん中の時刻にボールが来る所（胴から、前・横）・ボールの速さ（胴の向きの座標、2）。目の誤差程度のずれを足す。
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

import run_env as re_
import t1

N_ACT = t1.N_ACT
BALL_R = t1.BALL_R
PARK = (0.0, 100.0)                                # ボールを使わない時に置いておく所
NEVER = 10 ** 7
LEVELS = {1: 0.0, 2: 0.6}                          # 転がして置く割合（1：段階 2 止まったボール、2：段階 3 転がるボール）


def default_config(level=1) -> config_dict.ConfigDict:
    cfg = re_.default_config(1)
    cfg.level = level
    cfg.vx = [0.6, 1.8]
    cfg.naconmax = 16 * 8192
    cfg.kick_vx = [0.9, 1.5]                       # 蹴る時の前へ走る速さの指令（m/s）
    cfg.kick_vy = [-0.1, 0.1]
    cfg.kick_wz = [-0.1, 0.1]
    cfg.kick_first = [1.5, 3.5]                    # 最初の蹴る予定を決める時刻（秒）
    cfg.kick_gap = [1.0, 2.5]                      # ボールを片付けてから、次の予定を決めるまで（秒）
    cfg.kick_lead = 1.6                            # 予定を決めてから、蹴る 1 歩が始まるまでの最短（秒）
    cfg.place_lead = [0.6, 0.9]                    # 止まったボールを置くのは、蹴る 1 歩が始まるこれだけ前（秒）
    cfg.ball_x = [0.10, 0.45]                      # 蹴る 1 歩の真ん中の時刻の、胴から前へのボールの中心
    cfg.ball_y = 0.08                              # 蹴る足の線からの横のずれ（±）
    cfg.moving_p = LEVELS[level]
    cfg.ball_v = [0.3, 1.2]                        # 転がすボールの、蹴る 1 歩の真ん中の時刻の速さ（m/s）
    cfg.ball_come = 1.05                           # 転がすボールの来る向き：正面からロボットへ向かう向きから ±（rad）
    cfg.ball_side_p = 0.0                          # 転がすボールのうち、蹴る足の側の横から来るものの割合（シュート。issue #11）
    cfg.ball_come_side = [1.05, 1.6]               # その時の来る向き（rad、蹴る足の側へ）
    cfg.ball_behind_p = 0.0                        # 転がすボールのうち、蹴る足の側の斜め後ろから来るものの割合（速さは ball_v_behind）
                                                   # （スルーパスを受けてシュート。biped-pass-shoot P2-B）
    cfg.ball_come_behind = [1.6, 2.9]              # その時の来る向き（rad、蹴る足の側へ。π は真後ろ）
    cfg.ball_v_behind = [0.0, 1.0]                 # その時の、蹴る 1 歩の真ん中の時刻の速さ（m/s。0 は丁度そこで止まる。recv2 は 3 m/s 以上のスルーパス）
    cfg.ball_v_side = [-1.0, -1.0]                 # 横から来るボールの速さ（m/s）。負なら ball_v と同じ（受け手は 2 m/s 前後の横パスも受ける。11/06）
    cfg.roll_t = [1.0, 1.5]
    cfg.touch_dv = 0.3                             # 当たったとみなす、0.02 秒でのボールの速さの変わり（m/s）
    cfg.kick_left_p = 0.5
    cfg.kick_win = 0.3                             # 当てた後、ボールの速さを見る時間（秒）
    cfg.ball_noslip = t1.BALL_NOSLIP               # ボールは跳ねず滑らない（転がり摩擦だけ。11/05。t1.noslip_step）
    cfg.lift_win = 0.8                             # 当てた後、ボールの浮きを見る時間（秒）
    cfg.lift_tol = 0.02                            # 浮きとみなさない、ボールの中心の高さの余裕（m）
    cfg.aim_start = False                          # ボールの向き・速さの目標の向きを、当たった瞬間の胴の向きではなく、蹴る 1 歩が始まった時の向き
                                                   # （＋その後の回る指令の分）にする。場面では蹴る 1 歩の 0.2 秒前から向きを直さないので、
                                                   # 蹴る 1 歩の間に胴が回った分（4〜12°）がそのままパスの向きのずれになった（r8・r9。11/06）
    cfg.ball_v_cap = 3.0                           # ball_speed の頭打ち（m/s。3 m 以上転がるには約 2.2 m/s）
    cfg.kick_vt_obs = False                        # 蹴る予定の観測に「蹴った直後のボールの速さの目標」を足す（パス。biped-pass-shoot P1）
    cfg.kick_vt = [2.0, 6.0]                       # その目標の範囲（m/s）。パス（2.5〜4）もシュート（6）も
    cfg.post = 2.0                                 # 蹴った後の安定を見る時間（秒）
    cfg.obs_err = [0.02, 0.05]                     # 方策に渡すボールの位置（m）・速さ（m/s）の誤差（±）
    cfg.kick_steer_p = 0.0                         # 蹴る予定の間（蹴る 1 歩の 0.2 秒前まで）、1 回の指令ごとにこの割合で横・回る速さの指令を
                                                   # kick_vy・kick_wz の範囲で選び直す（本番で、予定の後も向きと横を直し続けるため）
    cfg.head_move = False                          # 首を動かす（本番で、目でボールを追う時の首の動きに慣れるため）
    cfg.head_yaw = [-1.2, 1.2]                     # 首の左右・上下の目標の範囲（rad）
    cfg.head_pitch = [0.0, 1.0]
    cfg.head_p = 0.05                              # 1 回の指令ごとに、首の目標を選び直す割合
    rs = cfg.reward_config.scales
    rs.kick_reach = 5.0                            # 蹴る 1 歩で、足先がボールの中心へ近づく
    rs.ball_speed = 10.0                           # 蹴る足で当てた直後の、胴の正面の向きのボールの速さ
    rs.ball_dir = 40.0                             # 当てた直後のボールの向きが、胴の正面に合う
    rs.kick_lat = 20.0                             # 当たった瞬間の、足先とボールの中心の横のずれが小さい（1 回ごと）
    rs.bad_touch = -100.0                          # 蹴る足以外で、または蹴る 1 歩の外でボールに触れる（1 回ごと）
    rs.post_orient = 0.0                           # 蹴った後：胴の傾き（段階 4 で使う）
    rs.ball_vt = 0.0                               # 当てた直後の、胴の正面の向きのボールの速さが、目標（kick_vt）に近い（パス）
    rs.ball_vt_lin = 0.0                           # 同じく、ずれに比例して減る（ずれ 0 で 1、4 m/s で 0）。鋭い ball_vt だけだと、ずれが大きい時に
                                                   # 手がかりがなく、目標によらず真ん中の速さで蹴るようになった（pass1。P1）
    rs.post_ang_vel = 0.0                          # 蹴った後：胴の回る速さ（ロール・ピッチ・ヨー）
    rs.ball_lift = 0.0                             # 当てた後 lift_win 秒の、ボールの浮き（m。床に置いた時の中心の高さから）。地をはうパス
    rs.post_yaw = 0.0                              # 蹴った後：保つ向き（当たった時の向き＋回る指令の分）からのずれ（issue #15）
    cfg.reward_config.sigma_reach = 0.01
    cfg.reward_config.sigma_dir = 0.005            # 約 4° で点が 1/e
    cfg.reward_config.sigma_lat = 0.0009           # 約 3 cm で点が 1/e
    cfg.reward_config.sigma_vt = 0.25              # 速さの目標とのずれ 0.5 m/s で点が 1/e
    return cfg


def config_stage4(cfg):
    """段階 4：蹴った後の安定を強く。押す力も強く。"""
    cfg.reward_config.scales.post_orient = -20.0
    cfg.reward_config.scales.post_ang_vel = -1.0
    cfg.push_force = [10.0, 80.0]
    return cfg


class RunKick(re_.Run):
    BALL = True
    FIRST_KEYS = re_.Run.FIRST_KEYS + ("k_next",)
    N_EXTRA = 9

    def _build(self):
        return t1.build_model(ball=True, leg_ball=True)

    def __init__(self, config: config_dict.ConfigDict = default_config(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config, config_overrides)
        m = self._mj_model
        self._bq = m.jnt_qposadr[m.joint("ball_free").id]
        self._bv = m.jnt_dofadr[m.joint("ball_free").id]
        self._decel = t1.ROLL_DECEL

    # ---------------------------------------------------------------- 左右反転の対応
    def _state_mirror(self):
        segs = super()._state_mirror()
        segs += [(np.array([0]), np.array([1.0])),                 # 予定があるか
                 (np.array([1, 0]), np.array([1.0, 1.0])),         # 蹴る足（左・右を入れ替える）
                 (np.array([0, 1]), np.array([1.0, 1.0])),         # 始まるまでの時間・最中か
                 (np.array([0, 1]), np.array([1.0, -1.0])),        # ボールの位置（前・横）
                 (np.array([0, 1]), np.array([1.0, -1.0]))]        # ボールの速さ
        if self._config.kick_vt_obs:
            segs += [(np.array([0]), np.array([1.0]))]               # 蹴った直後のボールの速さの目標（左右で変わらない）
        return segs

    def _priv_extra_mirror(self):
        return super()._priv_extra_mirror() + [
            (np.array([0, 1]), np.array([1.0, -1.0])),             # ボールの本当の位置（胴から）
            (np.array([0]), np.array([1.0])),                      # ボールの高さ（胴から）
            (np.array([0, 1, 2]), np.array([1.0, -1.0, 1.0])),     # ボールの速さ（胴の座標）
            (np.array([0, 1]), np.array([1.0, 1.0]))]              # 蹴った後の時間・最後に当てたか

    # ---------------------------------------------------------------- 小道具
    def _steps(self, sec):
        return jp.round(sec / self.dt).astype(jp.int32)

    def _uni(self, key, lo_hi):
        return jax.random.uniform(key, minval=lo_hi[0], maxval=lo_hi[1])

    def _yaw(self, data):
        R = data.xmat[self._trunk].reshape(3, 3)
        return jp.arctan2(R[1, 0], R[0, 0])

    def _toe(self, data, side):
        """蹴る足の足先（前の面の真ん中、足の原点から前へ TOE・下へ 1 cm）の位置。"""
        fk = jp.where(side == 0, self._feet[0], self._feet[1])
        return data.xpos[fk] + data.xmat[fk].reshape(3, 3) @ jp.array([t1.TOE, 0.0, -0.01])

    def _predict(self, p, v, t):
        """一定の減速で転がるボールの、t 秒後の位置。"""
        sp = jp.linalg.norm(v)
        t_stop = sp / jp.maximum(self._decel, 1e-6)
        tt = jp.minimum(t, t_stop)
        return p + v / jp.maximum(sp, 1e-6) * (sp * tt - 0.5 * self._decel * tt ** 2)

    # ---------------------------------------------------------------- 蹴る予定
    def _kick_init(self, rng):
        c = self._config
        return dict(k_side=jp.array(0, jp.int32), k_start=jp.array(NEVER, jp.int32), k_end=jp.array(NEVER, jp.int32),
                    k_place=jp.array(NEVER, jp.int32), k_aim=jp.zeros(()), k_bx=jp.zeros(()), k_by=jp.zeros(()),
                    k_move=jp.array(False), k_vc=jp.zeros(()), k_phi=jp.zeros(()), k_vt=jp.zeros(()),
                    k_active=jp.array(False), k_touch=jp.array(-1, jp.int32), k_good=jp.array(False),
                    k_last=jp.array(-NEVER, jp.int32), k_last_good=jp.array(False),
                    k_next=self._steps(self._uni(rng, c.kick_first)))

    def _schedule(self, info, data, rng):
        c = self._config
        k = jax.random.split(rng, 12)
        cmd = jp.array([self._uni(k[0], c.kick_vx), self._uni(k[1], c.kick_vy), self._uni(k[2], c.kick_wz)])
        side = 1 - jax.random.bernoulli(k[3], c.kick_left_p).astype(jp.int32)   # 0：左足で蹴る、1：右足で蹴る
        d = c.duty
        f = info["freq"]
        ph = jp.mod(info["phase"] + jp.where(side == 0, 0.0, 0.5), 1.0)
        delta = jp.mod(d - ph, 1.0)                                        # その足が次に振られ始めるまで（位相）
        extra = jp.ceil(jp.maximum(c.kick_lead * f - delta, 0.0))
        start = info["step"] + jp.round((delta + extra) / (f * self.dt)).astype(jp.int32)
        swing = jp.round((1 - d) / (f * self.dt)).astype(jp.int32)
        move = jax.random.bernoulli(k[8], c.moving_p)
        mid = start + swing // 2
        # 来る向き：正面から ±ball_come。ball_side_p の割合で、蹴る足の側の横（ball_come_side）から（左足なら左 = +）
        k_side_ = jax.random.split(k[11], 6)
        from_side = jax.random.bernoulli(k_side_[0], c.ball_side_p)
        phi = jp.where(from_side,
                       self._uni(k_side_[1], c.ball_come_side) * jp.where(side == 0, 1.0, -1.0),
                       self._uni(k_side_[2], (-c.ball_come, c.ball_come)))
        # ball_behind_p の割合で、蹴る足の側の斜め後ろから、遅く（ball_v_behind）
        behind = jax.random.bernoulli(k_side_[3], c.ball_behind_p)
        phi = jp.where(behind, self._uni(k_side_[4], c.ball_come_behind) * jp.where(side == 0, 1.0, -1.0), phi)
        v_front = self._uni(k[10], c.ball_v)
        if c.ball_v_side[0] >= 0.0:                                        # 横から来るボールは別の速さ（11/06）
            v_front = jp.where(from_side & ~behind, self._uni(jax.random.fold_in(k[10], 1), c.ball_v_side), v_front)
        vc = jp.where(behind, self._uni(k_side_[5], c.ball_v_behind), v_front)
        place = jp.where(move, mid - self._steps(self._uni(k[9], c.roll_t)), start - self._steps(self._uni(k[4], c.place_lead)))
        return dict(command=cmd, k_side=side, k_start=start, k_end=start + swing,
                    k_place=jp.maximum(place, info["step"] + 1),
                    k_move=move, k_vc=vc, k_phi=phi, k_vt=self._uni(k[5], c.kick_vt),
                    k_bx=self._uni(k[6], c.ball_x), k_by=self._uni(k[7], (-c.ball_y, c.ball_y)),
                    k_active=jp.array(True), k_touch=jp.array(-1, jp.int32), k_good=jp.array(False),
                    cmd_next=start + swing + self._steps(1.0))

    def _ball_spot(self, data, info):
        """蹴る 1 歩の真ん中の時刻に、振る足先が通るはずの所（指令の速さで進んだ先）。"""
        yaw = self._yaw(data)
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        t_c = (info["k_start"] + info["k_end"]) / 2 * self.dt - info["step"] * self.dt
        v = info["command"]
        v_w = jp.array([cy * v[0] - sy * v[1], sy * v[0] + cy * v[1]])
        lat = jp.where(info["k_side"] == 0, t1.FOOT_Y, -t1.FOOT_Y) + info["k_by"]
        off = jp.array([cy * info["k_bx"] - sy * lat, sy * info["k_bx"] + cy * lat])
        return data.xpos[self._trunk, :2] + v_w * t_c + off

    def _set_ball(self, data, xy, vel, cond):
        q = jp.array([xy[0], xy[1], BALL_R, 1.0, 0.0, 0.0, 0.0])
        v = jp.array([vel[0], vel[1], 0.0, -vel[1] / BALL_R, vel[0] / BALL_R, 0.0])
        qpos = jp.where(cond, data.qpos.at[self._bq:self._bq + 7].set(q), data.qpos)
        qvel = jp.where(cond, data.qvel.at[self._bv:self._bv + 6].set(v), data.qvel)
        return data.replace(qpos=qpos, qvel=qvel)

    def _place(self, data, info, cond):
        """止まったボールは spot に置く。転がるボールは、蹴る 1 歩の真ん中の時刻に spot を速さ k_vc で通るように手前から転がす。"""
        spot = self._ball_spot(data, info)
        phi = self._yaw(data) + jp.pi + info["k_phi"]
        u = jp.array([jp.cos(phi), jp.sin(phi)])
        T = ((info["k_start"] + info["k_end"]) / 2 - info["step"]) * self.dt
        s0 = info["k_vc"] + self._decel * T
        p0 = spot - u * (info["k_vc"] * T + 0.5 * self._decel * T ** 2)
        xy = jp.where(info["k_move"], p0, spot)
        vel = jp.where(info["k_move"], u * s0, jp.zeros(2))
        return self._set_ball(data, xy, vel, cond)

    # ---------------------------------------------------------------- 本体
    def _info0(self, data, rng):
        k1, k2 = jax.random.split(rng)
        info = super()._info0(data, k1)
        info.update(self._kick_init(k2))
        info["ball_v_prev"] = jp.zeros(2)
        info["ball_vref"] = jp.zeros(2)                                # ボールは滑らない：前の物理の 1 回に決めた水平の速さ
        info["post_yaw0"] = jp.zeros(())
        info["head"] = jp.zeros(2)
        return info

    def _metrics0(self):
        mt = super()._metrics0()
        mt.update(kicks=jp.zeros(()), kick_good=jp.zeros(()), kick_bad=jp.zeros(()), kick_speed=jp.zeros(()),
                  kick_dir_ok=jp.zeros(()), kick_lat_err=jp.zeros(()), kick_scheduled=jp.zeros(()),
                  post_tilt=jp.zeros(()), post_yaw_err=jp.zeros(()), kick_vt_err=jp.zeros(()), kick_vt_n=jp.zeros(()), kick_dir_err=jp.zeros(()),
                  ball_lift=jp.zeros(()), ball_lift_n=jp.zeros(()))
        return mt

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info, c = state.info, self._config
        ctrl = self._ctrl0.at[self._act_idx].add(action * c.action_scale)
        info["rng"], k1, k2, k3, k4, k5, k6, k7, k8, k9 = jax.random.split(info["rng"], 10)
        if c.head_move:                                                # 首の目標をときどき選び直す
            kh = jax.random.split(k8, 3)
            new_h = jp.array([self._uni(kh[0], c.head_yaw), self._uni(kh[1], c.head_pitch)])
            info["head"] = jp.where(jax.random.bernoulli(kh[2], c.head_p), new_h, info["head"])
            ctrl = ctrl.at[0:2].set(info["head"])
        data = self._push(state, info, (k1, k2, k3))
        if c.ball_noslip:                                              # ボールは跳ねず滑らない：物理の 1 回ごとに直す（t1.noslip_step）
            def sub(carry, _):
                d_, vref = carry
                d_ = mjx.step(self.mjx_model, d_.replace(ctrl=ctrl))
                qp, qv, vref = t1.noslip_step(d_.qpos, d_.qvel, vref, self._bq, self._bv, jp)
                return (d_.replace(qpos=qp, qvel=qv), vref), None
            (data, info["ball_vref"]), _ = jax.lax.scan(sub, (data, info["ball_vref"]), (), self.n_substeps)
        else:
            data = mjx_env.step(self.mjx_model, data, ctrl, self.n_substeps)
        info["step"] = info["step"] + 1
        info["phase"] = jp.mod(info["phase"] + info["freq"] * self.dt, 1.0)
        new_cmd = info["step"] >= info["cmd_next"]
        info["command"] = jp.where(new_cmd, self._sample_command(k4), info["command"])
        info["cmd_next"] = jp.where(new_cmd, info["step"] + jp.round(
            jax.random.uniform(k5, minval=c.cmd_interval[0], maxval=c.cmd_interval[1]) / self.dt).astype(jp.int32), info["cmd_next"])

        # 蹴る予定を決める・ボールを置く
        sched = (~info["k_active"]) & (info["step"] >= info["k_next"])
        new = self._schedule(info, data, k6)
        for k, v in new.items():
            info[k] = jp.where(sched, v, info[k])
        # 蹴る予定の間（蹴る 1 歩の 0.2 秒前まで）も、横・回る速さの指令がときどき変わる
        ks = jax.random.split(k9, 3)
        steer = info["k_active"] & (info["step"] < info["k_start"] - self._steps(0.2)) & jax.random.bernoulli(ks[0], c.kick_steer_p)
        info["command"] = jp.where(steer, info["command"].at[1].set(self._uni(ks[1], c.kick_vy)).at[2].set(self._uni(ks[2], c.kick_wz)),
                                   info["command"])
        place = info["k_active"] & (info["step"] == info["k_place"])
        data = self._place(data, info, place)
        # 当たったか：置いた後、ボールの速さが急に変わったら当たったとみなす。蹴る足の足先が近く、蹴る 1 歩の中なら良い当たり
        bp = data.qpos[self._bq:self._bq + 3]
        bv = data.qvel[self._bv:self._bv + 3]
        placed = info["k_active"] & (info["step"] > info["k_place"])
        touch = placed & (info["k_touch"] < 0) & (jp.linalg.norm(bv[:2] - info["ball_v_prev"]) > c.touch_dv)
        toe = self._toe(data, info["k_side"])
        other = self._toe(data, 1 - info["k_side"])
        near = jp.linalg.norm(toe - bp) < jp.linalg.norm(other - bp)
        good = near & (info["step"] >= info["k_start"] - 3) & (info["step"] <= info["k_end"] + 5)
        yaw = self._yaw(data)
        # 当たった瞬間の、足先とボールの中心の横のずれ（胴の向きに直角）
        rel = bp[:2] - toe[:2]
        lat = -jp.sin(yaw) * rel[0] + jp.cos(yaw) * rel[1]
        info["k_touch"] = jp.where(touch, info["step"], info["k_touch"])
        info["k_good"] = jp.where(touch, good, info["k_good"])
        aim_ = jp.where(info["step"] >= info["k_start"], info["post_yaw0"], yaw) if c.aim_start else yaw   # 蹴る 1 歩の前に当たった時は、その時の向き
        info["k_aim"] = jp.where(touch, aim_, info["k_aim"])
        info["k_last"] = jp.where(touch, info["step"], info["k_last"])
        info["k_last_good"] = jp.where(touch, good, info["k_last_good"])
        # 保つ向き：蹴る 1 歩が始まった時の向きから、その後の回る指令の分だけ進める（post_yaw の罰で使う。issue #15）。
        # 当たった時から測ると、当たる前（蹴る 1 歩の間）に体を回しても罰にならず、kick7 はそう覚えた
        k_begin = info["k_active"] & (info["step"] == info["k_start"])
        info["post_yaw0"] = jp.where(k_begin, yaw, info["post_yaw0"] + info["command"][2] * self.dt)
        # 片付ける：当てたら 2 秒後、当てなければ蹴る 1 歩の 0.6 秒後
        park_at = jp.where(info["k_touch"] >= 0, info["k_touch"] + self._steps(2.0), info["k_end"] + self._steps(0.6))
        park = info["k_active"] & (info["step"] >= park_at)
        data = self._set_ball(data, jp.array(PARK), jp.zeros(2), park)
        info["k_active"] = info["k_active"] & ~park
        info["k_next"] = jp.where(park, info["step"] + self._steps(self._uni(k7, c.kick_gap)), info["k_next"])
        for kk in ("k_start", "k_end", "k_place"):
            info[kk] = jp.where(park, NEVER, info[kk])
        info["k_touch"] = jp.where(park, -1, info["k_touch"])
        info["ball_v_prev"] = data.qvel[self._bv:self._bv + 2]

        kick_rewards = dict(bad_touch=(touch & ~good).astype(jp.float32),
                            kick_lat=jp.where(touch & good, jp.exp(-jp.square(lat) / c.reward_config.sigma_lat), 0.0))
        kick_metrics = dict(kicks=touch.astype(jp.float32), kick_good=(touch & good).astype(jp.float32),
                            kick_bad=(touch & ~good).astype(jp.float32),
                            kick_lat_err=jp.where(touch & good, jp.abs(lat), 0.0),
                            kick_scheduled=sched.astype(jp.float32))
        return self._finish(state, data, action, info, kick_rewards, kick_metrics)

    def _restart(self, info, restart):
        init = self._kick_init(info["rng"])
        for k in init:
            if k != "k_next":
                info[k] = jp.where(restart, init[k], info[k])
        info["post_yaw0"] = jp.where(restart, 0.0, info["post_yaw0"])

    # ---------------------------------------------------------------- 観測と報酬
    def _kick_obs(self, data, info):
        yaw = self._yaw(data)
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        act = info["k_active"]
        seen = act & (info["step"] >= info["k_place"])
        bp, bvw = data.qpos[self._bq:self._bq + 2], data.qvel[self._bv:self._bv + 2]
        t_mid = jp.maximum(((info["k_start"] + info["k_end"]) / 2 - info["step"]) * self.dt, 0.0)
        vp = self._predict(bp, bvw, t_mid) - data.xpos[self._trunk, :2]
        rel_mid = jp.array([cy * vp[0] + sy * vp[1], -sy * vp[0] + cy * vp[1]])
        t_to = jp.clip((info["k_start"] - info["step"]) * self.dt, 0.0, 1.5)
        during = act & (info["step"] >= info["k_start"]) & (info["step"] <= info["k_end"])
        side = jp.array([info["k_side"] == 0, info["k_side"] == 1], dtype=jp.float32) * act
        bvl = jp.array([cy * bvw[0] + sy * bvw[1], -sy * bvw[0] + cy * bvw[1]])
        return jp.hstack([act.astype(jp.float32), side, jp.where(act, t_to, 0.0), during.astype(jp.float32),
                          jp.where(seen, rel_mid, 0.0), jp.where(seen, bvl, 0.0)])

    def _get_obs(self, data, info):
        state, priv = self._base_obs(data, info)
        ko = self._kick_obs(data, info)
        c = self._config
        info["rng"], k1, k2 = jax.random.split(info["rng"], 3)
        ko = ko.at[5:7].add(jax.random.uniform(k1, (2,), minval=-c.obs_err[0], maxval=c.obs_err[0]) * ko[0])
        ko = ko.at[7:9].add(jax.random.uniform(k2, (2,), minval=-c.obs_err[1], maxval=c.obs_err[1]) * ko[0])
        R = data.xmat[self._trunk].reshape(3, 3)
        yaw = self._yaw(data)
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        v = data.qpos[self._bq:self._bq + 2] - data.xpos[self._trunk, :2]
        rel = jp.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]])
        bv = R.T @ data.qvel[self._bv:self._bv + 3]
        bz = data.qpos[self._bq + 2] - data.xpos[self._trunk, 2]
        since = jp.clip((info["step"] - info["k_last"]) * self.dt, 0.0, 5.0)
        state = jp.hstack([state, ko] + ([info["k_vt"] * ko[0:1]] if c.kick_vt_obs else []))
        return {"state": re_.clean(state),
                "privileged_state": re_.clean(jp.hstack([state, priv, rel, bz, bv, since, info["k_last_good"].astype(jp.float32)]))}

    def _get_reward(self, data, action, info, done):
        rewards, extra = super()._get_reward(data, action, info, done)
        c = self._config.reward_config
        cfg = self._config
        ph, d, stance, s = self._desired(info)
        during = info["k_active"] & (info["step"] >= info["k_start"]) & (info["step"] <= info["k_end"])
        kick_foot = jp.array([info["k_side"] == 0, info["k_side"] == 1])
        # 蹴る 1 歩では、蹴る足の高さの報酬は使わない
        heights = self.foot_low(data)
        h_tgt = cfg.swing_h * jp.sin(jp.pi * s)
        use = ~stance & ~(during & kick_foot)
        swing_err = jp.sum(jp.where(use, jp.square(heights - h_tgt), 0.0))
        rewards["swing_height"] = jp.exp(-swing_err / 0.002) * jp.any(use).astype(jp.float32)
        # 足先がボールへ近づく
        toe = self._toe(data, info["k_side"])
        bp = data.qpos[self._bq:self._bq + 3]
        reach = during & (info["k_touch"] < 0)
        rewards["kick_reach"] = jp.where(reach, jp.exp(-jp.sum(jp.square(toe - bp)) / c.sigma_reach), 0.0)
        # 当てた直後のボール：胴の正面（当たった瞬間の胴の向き）へ速く、向きのずれが小さい
        win = info["k_good"] & (info["k_touch"] >= 0) & (info["step"] - info["k_touch"] < self._steps(cfg.kick_win))
        bv = data.qvel[self._bv:self._bv + 2]
        a = jp.array([jp.cos(info["k_aim"]), jp.sin(info["k_aim"])])
        v_along = jp.dot(bv, a)
        ang = jp.arctan2(a[0] * bv[1] - a[1] * bv[0], v_along)
        sp = jp.linalg.norm(bv)
        rewards["ball_speed"] = jp.where(win, jp.clip(v_along, 0.0, cfg.ball_v_cap) / cfg.ball_v_cap, 0.0)
        rewards["ball_dir"] = jp.where(win & (sp > 0.5), jp.exp(-jp.square(ang) / c.sigma_dir), 0.0)
        rewards["ball_vt"] = jp.where(win, jp.exp(-jp.square(v_along - info["k_vt"]) / c.sigma_vt), 0.0)
        rewards["ball_vt_lin"] = jp.where(win, 1.0 - jp.clip(jp.abs(v_along - info["k_vt"]) / 4.0, 0.0, 1.0), 0.0)
        rewards["bad_touch"] = jp.zeros(())
        rewards["kick_lat"] = jp.zeros(())
        # 当てた後、ボールが浮く（地をはうパス）
        lift_on = info["k_good"] & (info["k_touch"] >= 0) & (info["step"] - info["k_touch"] < self._steps(cfg.lift_win))
        lift = jp.clip(bp[2] - t1.BALL_R - cfg.lift_tol, 0.0, 0.5)
        rewards["ball_lift"] = jp.where(lift_on, lift, 0.0)
        # 蹴った後の安定（段階 4）
        post = (info["k_last"] >= 0) & ((info["step"] - info["k_last"]) * self.dt < cfg.post)
        R = data.xmat[self._trunk].reshape(3, 3)
        g = R.T @ jp.array([0.0, 0.0, -1.0])
        rewards["post_orient"] = jp.where(post, jp.sum(jp.square(g[:2])), 0.0)
        rewards["post_ang_vel"] = jp.where(post, jp.sum(jp.square(data.qvel[3:6])), 0.0)
        dyaw = jp.mod(self._yaw(data) - info["post_yaw0"] + jp.pi, 2 * jp.pi) - jp.pi
        kick_step = info["k_active"] & (info["step"] >= info["k_start"]) & (info["step"] <= info["k_end"])
        rewards["post_yaw"] = jp.where(post | kick_step, jp.square(dyaw), 0.0)     # 蹴る 1 歩の間と、蹴った後
        extra["kick_speed"] = jp.where(win, v_along, 0.0)
        # 当てて 0.16 秒後のボールの向きが、胴の正面から 10° 以内か（1 回の蹴りに 1 回数える）
        extra["kick_dir_ok"] = (info["k_good"] & (info["step"] - info["k_touch"] == 8) & (jp.abs(ang) < jp.radians(10.0))).astype(jp.float32)
        extra["post_tilt"] = jp.where(post, jp.arccos(jp.clip(-g[2], -1.0, 1.0)), 0.0)
        at8 = info["k_good"] & (info["step"] - info["k_touch"] == 8)            # 当てて 0.16 秒後（1 回の蹴りに 1 回）
        extra["kick_vt_err"] = jp.where(at8, jp.abs(v_along - info["k_vt"]), 0.0)
        extra["kick_vt_n"] = at8.astype(jp.float32)
        extra["kick_dir_err"] = jp.where(at8, jp.degrees(jp.abs(ang)), 0.0)   # 当てて 0.16 秒後の、ボールの向きの目標からのずれ（°。kick_vt_n で割る）
        extra["post_yaw_err"] = jp.where(post, jp.abs(dyaw), 0.0)
        extra["ball_lift"] = jp.where(lift_on, lift, 0.0)
        extra["ball_lift_n"] = lift_on.astype(jp.float32)
        return rewards, extra
