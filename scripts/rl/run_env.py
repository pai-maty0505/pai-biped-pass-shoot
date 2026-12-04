"""段階 1：走る強化学習の環境（T1、左右対称の体）。**両足が同時に床に着かない**走り方。

soccer の段階 7.2（scripts/rl/run_env.py）を元にし、次を変えた。
- 足の時間割：どの速さの指令でも、床に着いている割合を DUTY（50 % より小さい）にする。片足ずつ床に着き、その間に両足が空中の時間がある。
  soccer は遅い時に 60 % で、両足が床に着く時間があった
- 両足が同時に床に着いたら罰（走り出しの START 秒は除く）
- 止まる指令はない（前へ VX の範囲で走る。横・回る速さは少し）
- 体は左右対称（t1.build_model）。観測の左右反転の対応（obs_mirror）を持ち、方策を左右対称にするのに使う（sym_net.py）

方策に渡すもの：胴の向き（重力の向き）・回る速さ・関節の角度と速さ・前の出力・指令の速さ（前・横・回る）・足の時間割の位相・
床に着いている割合・時間割の周波数。体の本当の速さは渡さない（価値だけに渡す）。
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

import t1

N_ACT = t1.N_ACT
LEVELS = {1: (0.3, 1.5), 2: (0.3, 2.0)}           # 前へ進む速さの指令の範囲（m/s）
DUTY = 0.38                                        # 床に着いている割合（1 往復のうち）。50 % より小さいので両足が空中の時間がある
FEET_GAP = 0.12                                    # 足の横の間の下限
_HX, _HY = 0.112, 0.05
# 足の裏の箱の 8 つの角（足の部品の座標）。床から離れたかは、一番低い角の高さで見る（soccer と同じ）
FOOT_CORNERS = np.array([[0.01 + sx * _HX, sy * _HY, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (0.0, -0.03)])
ON_H = 0.005                                       # これより低ければ床に着いている


def default_config(level=1) -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        episode_length=1000,                    # 20 秒
        action_repeat=1,
        action_scale=0.5,
        impl="warp",
        naconmax=8 * 8192,
        njmax=64,
        level=level,
        vx=list(LEVELS[level]),
        vy=[-0.3, 0.3], wz=[-0.5, 0.5],
        cmd_interval=[3.0, 6.0],                # 指令を変える間隔（秒）
        freq=[1.6, 2.0],                        # 足の時間割の周波数（Hz、1 秒の往復の回数）
        duty=DUTY,
        start=0.5,                              # 走り出し（両足が着いていてもよい時間、秒）
        swing_h=0.10,
        push_interval=[3.0, 6.0], push_force=[10.0, 60.0],
        noise_config=config_dict.create(level=1.0, scales=config_dict.create(
            joint_pos=0.02, joint_vel=1.0, gravity=0.05, gyro=0.2)),
        reward_config=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=2.0,
                tracking_ang_vel=1.5,
                contact=1.0,                    # 足が床に着いているかが時間割に合う
                flight=3.0,                     # 時間割で空中の間に、本当に両足が離れている
                double_support=-3.0,            # 両足が同時に床に着いている（走り出しの後）
                swing_height=0.5,
                orientation=-2.0,
                base_height=-10.0,
                lin_vel_z=-0.1,
                ang_vel_xy=-0.05,
                action_rate=-0.01,
                torques=-1e-5,
                dof_pos_limits=-1.0,
                feet_slip=-0.25,
                feet_distance=-10.0,
                arm_pose=-0.05,
                termination=-50.0,
                alive=0.5,
            ),
            sigma_vel=0.05, sigma_ang=0.02, avg_t=0.5, base_h=0.66,
        ),
    )


def clean(x, lim=100.0):
    """観測に壊れた値（nan・無限大）が混じったら 0 にし、大きすぎる値は切る（soccer で学習が nan で壊れたため）。"""
    return jp.clip(jp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -lim, lim)


class Run(mjx_env.MjxEnv):
    BALL = False

    def __init__(self, config: config_dict.ConfigDict = default_config(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config, config_overrides)
        m = self._build()
        m.opt.timestep = self.sim_dt
        self._mj_model = m
        self._mjx_model = mjx.put_model(m, impl=self._config.impl)
        self._xml_path = t1.T1_XML.as_posix()
        q0 = t1.home_qpos()
        if self.BALL:
            q0 = np.concatenate([q0, [0.0, 100.0, t1.BALL_R, 1, 0, 0, 0]])
        self._q0 = jp.array(q0)
        self._nq_body = 7 + m.nu
        self._ctrl0 = jp.array(q0[7:7 + m.nu])
        self._act_idx = jp.arange(t1.ACT0, t1.ACT0 + N_ACT)
        self._trunk = m.body("Trunk").id
        self._feet = np.array([m.body(f).id for f in t1.FEET])
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(t1.ACT0, t1.ACT0 + N_ACT)]
        self._arm_mask = jp.array([not any(k in n for k in ("Hip", "Knee", "Ankle")) for n in names], dtype=jp.float32)
        jid = [m.actuator_trnid[a, 0] for a in range(t1.ACT0, t1.ACT0 + N_ACT)]
        rng = np.array([m.jnt_range[j] for j in jid])
        mid, half = rng.mean(axis=1), (rng[:, 1] - rng[:, 0]) / 2
        self._q_lo, self._q_hi = jp.array(mid - 0.95 * half), jp.array(mid + 0.95 * half)

    def _build(self):
        return t1.build_model()

    @property
    def action_size(self) -> int:
        return N_ACT

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    # ---------------------------------------------------------------- 左右反転の対応
    def _state_mirror(self):
        """方策の観測（state）の左右反転：(perm, sign)。反転後の i 番目 = sign[i] × 元の perm[i] 番目。"""
        ap, asg = t1.act_mirror(self.mj_model)
        segs = []

        def seg(perm, sign):
            segs.append((np.asarray(perm), np.asarray(sign, dtype=float)))

        seg([0, 1, 2], [1, -1, 1])                 # 重力の向き
        seg([0, 1, 2], [-1, 1, -1])                # 回る速さ（軸性ベクトル）
        for _ in range(3):                         # 関節の角度・速さ・前の出力
            seg(ap, asg)
        seg([0, 1, 2], [1, -1, -1])                # 指令（前・横・回る）
        seg([0, 1], [-1, -1])                      # 位相の cos・sin（左右を入れ替えると位相が半周ずれる）
        seg([0, 1], [1, 1])                        # 床に着いている割合・周波数
        return segs

    def _priv_extra_mirror(self):
        jp_, js = t1.joint_mirror(self.mj_model)
        return [(np.array([0, 1, 2]), np.array([1.0, -1, 1])),      # 体の速さ
                (np.array([0]), np.array([1.0])),                   # 胴の高さ
                (np.array([1, 0]), np.array([1.0, 1.0])),           # 足の高さ（左右を入れ替える）
                (jp_, js)]                                          # 関節の力

    @staticmethod
    def _join(segs):
        perm, sign, off = [], [], 0
        for p, s in segs:
            perm.append(p + off)
            sign.append(s)
            off += len(p)
        return np.concatenate(perm), np.concatenate(sign)

    def obs_mirror(self):
        """{観測の名前: (perm, sign)}。sym_net.py で方策・価値を左右対称にするのに使う。"""
        st = self._state_mirror()
        return {"state": self._join(st), "privileged_state": self._join(st + self._priv_extra_mirror())}

    # ---------------------------------------------------------------- 指令と時間割
    def _sample_command(self, rng):
        c = self._config
        k1, k2, k3 = jax.random.split(rng, 3)
        return jp.array([jax.random.uniform(k1, minval=c.vx[0], maxval=c.vx[1]),
                         jax.random.uniform(k2, minval=c.vy[0], maxval=c.vy[1]),
                         jax.random.uniform(k3, minval=c.wz[0], maxval=c.wz[1])])

    def _desired(self, info):
        """足ごとの位相（0〜1。左が 0、右が半周ずれ）と、床に着いているはずか、振る間の進み具合。"""
        ph = jp.mod(info["phase"] + jp.array([0.0, 0.5]), 1.0)
        d = self._config.duty
        stance = ph < d
        s = jp.clip((ph - d) / (1 - d), 0.0, 1.0)
        return ph, d, stance, s

    def _info0(self, data, rng):
        c = self._config
        k2, k3, k4, k5 = jax.random.split(rng, 4)
        return {"step": 0, "last_act": jp.zeros(N_ACT),
                "command": self._sample_command(k2),
                "cmd_next": jp.round(jax.random.uniform(k3, minval=c.cmd_interval[0], maxval=c.cmd_interval[1]) / self.dt).astype(jp.int32),
                "freq": jax.random.uniform(k4, minval=c.freq[0], maxval=c.freq[1]),
                "phase": jp.zeros(()),
                "feet_prev": data.xpos[self._feet],
                "v_avg": jp.zeros(3),
                "push_next": jp.round(jax.random.uniform(k5, minval=c.push_interval[0], maxval=c.push_interval[1]) / self.dt).astype(jp.int32),
                "push_vec": jp.zeros(3), "push_left": 0}

    FIRST_KEYS = ("command", "cmd_next", "freq", "feet_prev", "push_next")

    def reset(self, rng: jax.Array) -> mjx_env.State:
        c = self._config
        rng, k1, k2 = jax.random.split(rng, 3)
        nb = self._nq_body
        q = self._q0.at[7:nb].add(jax.random.uniform(k1, (nb - 7,), minval=-0.03, maxval=0.03))
        data = mjx_env.make_data(self.mj_model, qpos=q, qvel=jp.zeros(self.mjx_model.nv), ctrl=self._ctrl0,
                                 impl=self.mjx_model.impl.value, naconmax=c.naconmax, njmax=c.njmax)
        data = mjx.forward(self.mjx_model, data)
        info = {"rng": rng}
        info.update(self._info0(data, k2))
        info["first"] = {k: info[k] for k in self.FIRST_KEYS}
        metrics = {f"reward/{k}": jp.zeros(()) for k in c.reward_config.scales.keys()}
        metrics.update(self._metrics0())
        obs = self._get_obs(data, info)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def _metrics0(self):
        return dict(vel_err=jp.zeros(()), yaw_err=jp.zeros(()), flight=jp.zeros(()), contact_ok=jp.zeros(()),
                    double=jp.zeros(()))

    def _push(self, state, info, keys):
        c = self._config
        k1, k2, k3 = keys
        start_push = info["step"] >= info["push_next"]
        ang = jax.random.uniform(k1, minval=-jp.pi, maxval=jp.pi)
        mag = jax.random.uniform(k2, minval=c.push_force[0], maxval=c.push_force[1])
        info["push_vec"] = jp.where(start_push, jp.array([jp.cos(ang), jp.sin(ang), 0.0]) * mag, info["push_vec"])
        info["push_left"] = jp.where(start_push, 5, info["push_left"])
        info["push_next"] = jp.where(start_push, info["step"] + jp.round(
            jax.random.uniform(k3, minval=c.push_interval[0], maxval=c.push_interval[1]) / self.dt).astype(jp.int32), info["push_next"])
        xfrc = jp.zeros((self.mjx_model.nbody, 6)).at[self._trunk, :3].set(jp.where(info["push_left"] > 0, info["push_vec"], 0.0))
        info["push_left"] = jp.maximum(info["push_left"] - 1, 0)
        return state.data.replace(xfrc_applied=xfrc)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info, c = state.info, self._config
        ctrl = self._ctrl0.at[self._act_idx].add(action * c.action_scale)
        info["rng"], k1, k2, k3, k4, k5 = jax.random.split(info["rng"], 6)
        data = self._push(state, info, (k1, k2, k3))
        data = mjx_env.step(self.mjx_model, data, ctrl, self.n_substeps)
        info["step"] = info["step"] + 1
        info["phase"] = jp.mod(info["phase"] + info["freq"] * self.dt, 1.0)
        new_cmd = info["step"] >= info["cmd_next"]
        info["command"] = jp.where(new_cmd, self._sample_command(k4), info["command"])
        info["cmd_next"] = jp.where(new_cmd, info["step"] + jp.round(
            jax.random.uniform(k5, minval=c.cmd_interval[0], maxval=c.cmd_interval[1]) / self.dt).astype(jp.int32), info["cmd_next"])
        return self._finish(state, data, action, info)

    def _finish(self, state, data, action, info, extra_rewards=None, extra_metrics=None):
        c = self._config
        obs = self._get_obs(data, info)
        done = self._get_termination(data)
        rewards, extra = self._get_reward(data, action, info, done)
        if extra_rewards:
            rewards.update(extra_rewards)
        rewards = {k: v * c.reward_config.scales[k] for k, v in rewards.items()}
        reward = jp.clip(jp.nan_to_num(sum(rewards.values()) * self.dt, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        info["last_act"] = action
        info["feet_prev"] = data.xpos[self._feet]
        info["v_avg"] = extra.pop("v_avg_new")
        restart = done | (info["step"] >= c.episode_length)
        info["step"] = jp.where(restart, 0, info["step"])
        info["last_act"] = jp.where(restart, jp.zeros(N_ACT), info["last_act"])
        info["phase"] = jp.where(restart, 0.0, info["phase"])
        info["v_avg"] = jp.where(restart, jp.zeros(3), info["v_avg"])
        info["push_left"] = jp.where(restart, 0, info["push_left"])
        self._restart(info, restart)
        for k in self.FIRST_KEYS:
            info[k] = jp.where(restart, info["first"][k], info[k])
        for k, v in rewards.items():
            state.metrics[f"reward/{k}"] = v
        state.metrics.update(**extra)
        if extra_metrics:
            state.metrics.update(**extra_metrics)
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype), info=info)

    def _restart(self, info, restart):
        pass

    def foot_low(self, data):
        """それぞれの足の、足の裏の箱の一番低い角の高さ。"""
        R = data.xmat[self._feet].reshape(2, 3, 3)
        z = data.xpos[self._feet, 2][:, None] + jp.einsum("fij,cj->fci", R, jp.array(FOOT_CORNERS))[:, :, 2]
        return jp.min(z, axis=1)

    def _get_termination(self, data):
        up = data.xmat[self._trunk].reshape(3, 3)[2, 2]
        bad = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any() | (jp.abs(data.qvel).max() > 1e3)
        return (up < 0.5) | (data.xpos[self._trunk, 2] < 0.40) | bad

    def _base_obs(self, data, info):
        info["rng"], *keys = jax.random.split(info["rng"], 5)
        nz = self._config.noise_config

        def noisy(x, scale, key):
            return x + (2 * jax.random.uniform(key, shape=x.shape) - 1) * nz.level * scale

        R = data.xmat[self._trunk].reshape(3, 3)
        gravity = R.T @ jp.array([0.0, 0.0, -1.0])
        q = data.qpos[7:][self._act_idx]
        dq = data.qvel[6:][self._act_idx]
        state = jp.hstack([
            noisy(gravity, nz.scales.gravity, keys[0]),
            noisy(data.qvel[3:6], nz.scales.gyro, keys[1]),
            noisy(q, nz.scales.joint_pos, keys[2]) - self._ctrl0[self._act_idx],
            noisy(dq, nz.scales.joint_vel, keys[3]) * 0.1,
            info["last_act"],
            info["command"],
            jp.cos(2 * jp.pi * info["phase"]), jp.sin(2 * jp.pi * info["phase"]),
            self._config.duty, info["freq"],
        ])
        v_loc = R.T @ data.qvel[:3]
        priv = jp.hstack([v_loc, data.xpos[self._trunk, 2:3], self.foot_low(data), data.actuator_force])
        return state, priv

    def _get_obs(self, data, info):
        state, priv = self._base_obs(data, info)
        return {"state": clean(state), "privileged_state": clean(jp.hstack([state, priv]))}

    def _get_reward(self, data, action, info, done):
        c = self._config.reward_config
        R = data.xmat[self._trunk].reshape(3, 3)
        g = R.T @ jp.array([0.0, 0.0, -1.0])
        yaw = jp.arctan2(R[1, 0], R[0, 0])
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        v = data.qvel[0:3]
        v_loc = jp.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]])
        cmd = info["command"]
        a_ = self.dt / c.avg_t
        v_avg = (1 - a_) * info["v_avg"] + a_ * jp.array([v_loc[0], v_loc[1], data.qvel[5]])
        vel_err = jp.sum(jp.square(v_avg[:2] - cmd[:2]))
        yaw_err = jp.square(v_avg[2] - cmd[2])
        ph, d, stance, s = self._desired(info)
        heights = self.foot_low(data)
        on = heights < ON_H
        started = info["step"] * self.dt >= self._config.start
        contact_ok = jp.mean((on == stance).astype(jp.float32))
        flight_plan = ~stance[0] & ~stance[1]
        flight = flight_plan & ~on[0] & ~on[1]
        double = on[0] & on[1] & started
        h_tgt = self._config.swing_h * jp.sin(jp.pi * s)
        swing_err = jp.sum(jp.where(~stance, jp.square(heights - h_tgt), 0.0))
        fv = (data.xpos[self._feet] - info["feet_prev"]) / self.dt
        slip = jp.sum(jp.where(on, jp.sum(jp.square(fv[:, :2]), axis=1), 0.0))
        rel = data.xpos[self._feet[0], :2] - data.xpos[self._feet[1], :2]
        lat = -sy * rel[0] + cy * rel[1]                                            # 左足が右足より左にある量
        q = data.qpos[7:][self._act_idx]
        rewards = {
            "tracking_lin_vel": jp.exp(-vel_err / c.sigma_vel),
            "tracking_ang_vel": jp.exp(-yaw_err / c.sigma_ang),
            "contact": contact_ok,
            "flight": flight.astype(jp.float32),
            "double_support": double.astype(jp.float32),
            "swing_height": jp.exp(-swing_err / 0.002) * jp.any(~stance).astype(jp.float32),
            "orientation": jp.sum(jp.square(g[:2])),
            "base_height": jp.square(data.xpos[self._trunk, 2] - c.base_h),
            "lin_vel_z": jp.square(v[2]),
            "ang_vel_xy": jp.sum(jp.square(data.qvel[3:5])),
            "action_rate": jp.sum(jp.square(action - info["last_act"])),
            "torques": jp.sum(jp.square(data.actuator_force)),
            "dof_pos_limits": jp.sum(jp.maximum(self._q_lo - q, 0.0) + jp.maximum(q - self._q_hi, 0.0)),
            "feet_slip": jp.minimum(slip, 10.0),
            "feet_distance": jp.maximum(FEET_GAP - lat, 0.0),
            "arm_pose": jp.sum(self._arm_mask * jp.square(q - self._ctrl0[self._act_idx])),
            "termination": done.astype(jp.float32),
            "alive": jp.array(1.0),
        }
        extra = dict(vel_err=jp.sqrt(vel_err), yaw_err=jp.sqrt(yaw_err), flight=flight.astype(jp.float32),
                     contact_ok=contact_ok, double=double.astype(jp.float32), v_avg_new=v_avg)
        return rewards, extra


def domain_randomize(model: mjx.Model, rng: jax.Array, env):
    """床の摩擦・関節の摩擦・部品の重さを少し変える（soccer と同じ）。ボールの重さは変えない：このボールのモデルは、
    重さを変えると転がりの減速が大きく変わる（0.40 kg で約 0.27、0.43 kg で 0.76、0.44 kg で約 1.2 m/s²。重さ 0.43 kg で合わせてある）。"""
    floor = env.mj_model.geom("floor").id
    keep = np.ones(env.mj_model.nbody, dtype=bool)
    if "ball" in [env.mj_model.body(i).name for i in range(env.mj_model.nbody)]:
        keep[env.mj_model.body("ball").id] = False
    keep = jp.asarray(keep)

    @jax.vmap
    def rand(rng):
        rng, k1, k2, k3 = jax.random.split(rng, 4)
        geom_friction = model.geom_friction.at[floor, 0].set(jax.random.uniform(k1, minval=0.5, maxval=1.2))
        frictionloss = model.dof_frictionloss.at[6:].set(
            model.dof_frictionloss[6:] * jax.random.uniform(k2, shape=(model.nv - 6,), minval=0.5, maxval=2.0))
        body_mass = model.body_mass * jp.where(keep, jax.random.uniform(k3, shape=(model.nbody,), minval=0.92, maxval=1.08), 1.0)
        return geom_friction, frictionloss, body_mass

    geom_friction, frictionloss, body_mass = rand(rng)
    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    in_axes = in_axes.tree_replace({"geom_friction": 0, "dof_frictionloss": 0, "body_mass": 0})
    model = model.tree_replace({"geom_friction": geom_friction, "dof_frictionloss": frictionloss, "body_mass": body_mass})
    return model, in_axes
