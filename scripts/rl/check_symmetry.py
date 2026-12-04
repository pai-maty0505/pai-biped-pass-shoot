#!/usr/bin/env python3
"""段階 0 の確かめ：体のモデル・観測・方策が左右対称になっているか。

    .venv/bin/python scripts/rl/check_symmetry.py

1. 体：左右の部品の重さ・重心・慣性の差（元のモデルと、対称にしたモデル）
2. 物理：ある状態と関節の目標から 1 秒動かした結果と、左右反転した状態と目標から動かした結果を反転したものの差
3. 観測：左右反転した体の観測が、観測を左右反転したものと同じか（誤差なし）
4. 方策：学習前の（ランダムな重みの）左右対称の方策で、π(M_s s) = M_a π(s) か
"""

import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t1  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def body_asym(m):
    """左右の対の部品で、重さ（相対）・重心の位置（m）・慣性（相対）の差の最大。"""
    dm = dp = di = 0.0
    for b in range(1, m.nbody):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        pn = t1.partner(n)
        p = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pn)
        I = t1._full_inertia(m.body_inertia[b], m.body_iquat[b])
        Ip = t1.S @ t1._full_inertia(m.body_inertia[p], m.body_iquat[p]) @ t1.S
        dm = max(dm, abs(m.body_mass[b] - m.body_mass[p]) / m.body_mass[b])
        dp = max(dp, np.abs(m.body_ipos[b] - t1.S @ m.body_ipos[p]).max(), np.abs(m.body_pos[b] - t1.S @ m.body_pos[p]).max())
        di = max(di, np.abs(I - Ip).max() / np.abs(I).max())
    return dict(mass_rel=dm, pos_m=dp, inertia_rel=di)


def physics_asym(m, q0, T=1.0, seed=0):
    """状態 s・目標 u から T 秒動かした結果と、反転した s・u から動かして反転し戻した結果の、関節の角度の差の最大（rad）。"""
    rng = np.random.default_rng(seed)
    perm, sign = t1.joint_mirror(m)
    d1, d2 = mujoco.MjData(m), mujoco.MjData(m)
    q = q0.copy()
    q[7:] += rng.uniform(-0.1, 0.1, m.nu)
    d1.qpos[:] = q
    d2.qpos[:] = t1.mirror_qpos(m, q)
    worst = 0.0
    for k in range(int(T / 0.02)):
        u = q0[7:] + rng.uniform(-0.2, 0.2, m.nu)
        d1.ctrl[:] = u
        d2.ctrl[:] = sign * u[perm]
        for _ in range(10):
            mujoco.mj_step(m, d1)
            mujoco.mj_step(m, d2)
        back = t1.mirror_qpos(m, d2.qpos)
        worst = max(worst, np.abs(back[7:] - d1.qpos[7:]).max())
    return worst, float(np.abs(t1.mirror_qpos(m, d2.qpos)[:3] - d1.qpos[:3]).max())


def build_orig():
    """元の（対称にしない）モデル。当たり判定などは学習の環境と同じ。"""
    return t1.build_model(symmetric=False)


def main():
    res = {}
    m_orig, m_sym = build_orig(), t1.build_model()
    res["body_orig"], res["body_sym"] = body_asym(m_orig), body_asym(m_sym)
    q_orig, q_sym = t1.home_qpos(symmetric=False), t1.home_qpos()
    for name, m, q in (("orig", m_orig, q_orig), ("sym", m_sym, q_sym)):
        w, p = physics_asym(m, q)
        res[f"physics_{name}"] = dict(joint_rad=w, trunk_pos_m=p)

    # 観測と方策（学習の環境）
    import run_env
    import sym_net
    from brax.training.acme import running_statistics
    from train import ppo_params

    cfg = run_env.default_config(1)
    cfg.noise_config.level = 0.0
    env = run_env.Run(cfg)
    mirror = sym_net.mirror_fn(env)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    for _ in range(30):
        state = jax.jit(env.step)(state, jax.random.uniform(jax.random.PRNGKey(_), (env.action_size,), minval=-0.5, maxval=0.5))
    from mujoco import mjx
    d, info = mjx.forward(env.mjx_model, state.data), dict(state.info)   # 1 歩の後の qpos と位置・向きをそろえる
    m = env.mj_model
    qm = jp.asarray(t1.mirror_qpos(m, np.asarray(d.qpos)))
    vm = jp.asarray(t1.mirror_qvel(m, np.asarray(d.qvel)))
    ap, asg = t1.act_mirror(m)
    dm = d.replace(qpos=qm, qvel=vm, ctrl=jp.asarray(t1.mirror_qpos(m, np.r_[np.zeros(7), np.asarray(d.ctrl)])[7:]))
    from mujoco import mjx
    dm = mjx.forward(env.mjx_model, dm)
    dm = dm.replace(actuator_force=jp.asarray(t1.joint_mirror(m)[1] * np.asarray(d.actuator_force)[t1.joint_mirror(m)[0]]))
    info_m = dict(info)
    info_m["phase"] = jp.mod(info["phase"] + 0.5, 1.0)
    info_m["command"] = info["command"] * jp.array([1.0, -1.0, -1.0])
    info_m["last_act"] = info["last_act"][ap] * asg
    o = env._get_obs(d, dict(info))
    om = env._get_obs(dm, info_m)
    mo = mirror(o)
    res["obs_state_err"] = float(jp.abs(om["state"] - mo["state"]).max())
    res["obs_state_err_idx"] = int(jp.argmax(jp.abs(om["state"] - mo["state"])))
    res["obs_priv_err"] = float(jp.abs(om["privileged_state"] - mo["privileged_state"]).max())

    params, net, _ = ppo_params(cfg, 1, 8, 1)
    obs_size = {k: v.shape for k, v in o.items()}
    nets = sym_net.factory(env, net)(obs_size, env.action_size, running_statistics.normalize)
    norm = running_statistics.init_state({k: jax.ShapeDtypeStruct(v.shape, jp.float32) for k, v in o.items()})
    # 正規化の統計を左右非対称にしておく（それでも方策は対称になるはず）
    norm = norm.replace(mean={k: v + 0.3 * jax.random.normal(jax.random.PRNGKey(1), v.shape) for k, v in norm.mean.items()})
    pp = nets.policy_network.init(jax.random.PRNGKey(2))
    vp = nets.value_network.init(jax.random.PRNGKey(3))
    batch = {k: v[None] + 0.5 * jax.random.normal(jax.random.PRNGKey(4), (16,) + v.shape) for k, v in o.items()}
    a = nets.policy_network.apply(norm, pp, batch)
    b = nets.policy_network.apply(norm, pp, mirror(batch))
    n = env.action_size
    pa, sa = jp.asarray(ap), jp.asarray(asg)
    res["policy_mean_err"] = float(jp.abs(b[:, :n] - a[:, :n][:, pa] * sa).max())
    res["policy_std_err"] = float(jp.abs(b[:, n:] - a[:, n:][:, pa]).max())
    res["value_err"] = float(jp.abs(nets.value_network.apply(norm, vp, batch) - nets.value_network.apply(norm, vp, mirror(batch))).max())
    res["policy_mean_abs"] = float(jp.abs(a[:, :n]).mean())
    print(json.dumps(res, indent=1, ensure_ascii=False))
    (ROOT / "out").mkdir(exist_ok=True)
    (ROOT / "out" / "check_symmetry.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
