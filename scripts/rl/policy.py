"""学習した方策を読み込み、ふつうの MuJoCo（CPU）の場面で動かすための道具。

学習の環境と同じ観測を numpy で作り、方策（左右対称の包み sym_net を通したもの、JAX）で 21 関節の目標を出す。
"""

import json
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

import envs
import sym_net
import t1

ROOT = t1.ROOT


def load(name, params_file="params.pkl"):
    """models/<name> の方策 → (方策の関数（観測 state → 行動）, 環境の設定, 学習の環境)。"""
    conf = json.loads((ROOT / "models" / name / "config.json").read_text())
    cfg = envs.config(conf["env_name"], conf["env"]["level"])
    for k, v in conf["env"].items():
        if k in cfg and not isinstance(v, dict):
            cfg[k] = v
    cfg.impl = "jax"                                     # 観測の大きさを知るためだけに作る（GPU の Warp は使わない）
    env = envs.make(conf["env_name"], cfg)
    st = env.reset(jax.random.PRNGKey(0)).obs
    obs_size = {k: v.shape for k, v in st.items()}
    nets = sym_net.factory(env, conf["network"], sym=conf.get("sym", True))(
        obs_size, env.action_size, running_statistics.normalize)
    params = brax_model.load_params(str(ROOT / "models" / name / params_file))
    infer = jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))
    npriv = obs_size["privileged_state"][0]

    def pol(o):
        return np.asarray(infer({"state": jp.asarray(o, dtype=jp.float32)[None], "privileged_state": jp.zeros((1, npriv))},
                                jax.random.PRNGKey(0))[0][0])
    return pol, cfg, env


def foot_load(m, d, feet):
    """それぞれの足が床から受ける縦の力（N）。"""
    out = np.zeros(len(feet))
    f6 = np.zeros(6)
    for k in range(d.ncon):
        c = d.contact[k]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for i, f in enumerate(feet):
            if (b1 == f and b2 == 0) or (b2 == f and b1 == 0):
                mujoco.mj_contactForce(m, d, k, f6)
                out[i] += abs((c.frame.reshape(3, 3).T @ f6[:3])[2])
    return out


class RunController:
    """学習の環境（run_env.Run）と同じ観測を作り、方策で 21 関節の目標を出す。"""

    def __init__(self, m, policy, cfg, freq=1.8, dt=0.02):
        self.m, self.policy, self.cfg, self.freq, self.dt = m, policy, cfg, freq, dt
        tm = t1.build_model()
        names = [mujoco.mj_id2name(tm, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(t1.ACT0, t1.ACT0 + t1.N_ACT)]
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names])
        tj = [m.actuator_trnid[a][0] for a in self.act]
        self.qadr = np.array([m.jnt_qposadr[j] for j in tj])
        self.dadr = np.array([m.jnt_dofadr[j] for j in tj])
        home = t1.home_qpos()
        self.ctrl0 = home[7:7 + tm.nu][t1.ACT0:t1.ACT0 + t1.N_ACT]
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "Trunk")
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in t1.FEET]
        self.last_act = np.zeros(t1.N_ACT)
        self.phase = 0.0
        self.cmd = np.zeros(3)

    def base_obs(self, d):
        R = d.xmat[self.trunk].reshape(3, 3)
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        return np.hstack([grav, d.qvel[3:6], d.qpos[self.qadr] - self.ctrl0, d.qvel[self.dadr] * 0.1, self.last_act, self.cmd,
                          np.cos(2 * np.pi * self.phase), np.sin(2 * np.pi * self.phase), self.cfg.duty, self.freq])

    def obs(self, d):
        return self.base_obs(d).astype(np.float32)

    def act_step(self, d):
        a = self.policy(self.obs(d))
        self.last_act = a
        d.ctrl[self.act] = self.ctrl0 + a * self.cfg.action_scale
        self.phase = (self.phase + self.freq * self.dt) % 1.0
        return a
