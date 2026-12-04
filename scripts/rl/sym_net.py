"""左右対称の方策と価値（Brax の PPO のネットワークを包む）。

方策の出力（行動の平均と、ばらつきの元の値）を、
    f_sym(s) = ( f(s) + M_a f(M_s s) ) / 2
にする。M_s は観測の左右反転、M_a は行動の左右反転（関節の左右を入れ替え、横に倒す・ひねる関節は符号を変える）。
ばらつきは符号を変えずに入れ替えだけする。こうすると f_sym(M_s s) = M_a f_sym(s) が必ず成り立ち、
左足で蹴る動きと右足で蹴る動きは作りの上で鏡写しになる（体のモデルも左右対称なので、物理も鏡写し）。
価値も V_sym(s) = ( V(s) + V(M_s s) ) / 2 にする。

重みの形は元のネットワークと同じ（保存・読み込みはそのまま使える。ただし動かす時も、この包みを使うこと）。
"""

import jax.numpy as jp
from brax.training import networks
from brax.training.agents.ppo import networks as ppo_networks

import t1


def mirror_fn(env):
    """観測（dict）を左右反転する関数。"""
    maps = {k: (jp.asarray(p), jp.asarray(s, dtype=jp.float32)) for k, (p, s) in env.obs_mirror().items()}

    def mirror(obs):
        out = dict(obs)
        for k, (p, s) in maps.items():
            if k in obs:
                out[k] = obs[k][..., p] * s
        return out
    return mirror


def factory(env, net_kwargs, sym=True):
    """ppo.train の network_factory に渡すもの。"""
    perm, sign = t1.act_mirror(env.mj_model)
    perm, sign = jp.asarray(perm), jp.asarray(sign, dtype=jp.float32)
    mirror = mirror_fn(env)
    n = env.action_size

    def make(observation_size, action_size, preprocess_observations_fn, **kw):
        nets = ppo_networks.make_ppo_networks(observation_size, action_size,
                                              preprocess_observations_fn=preprocess_observations_fn,
                                              **{**net_kwargs, **kw})
        if not sym:
            return nets
        pol, val = nets.policy_network, nets.value_network

        def pol_apply(processor_params, policy_params, obs):
            a = pol.apply(processor_params, policy_params, obs)
            b = pol.apply(processor_params, policy_params, mirror(obs))
            mean = (a[..., :n] + b[..., :n][..., perm] * sign) / 2
            std = (a[..., n:] + b[..., n:][..., perm]) / 2
            return jp.concatenate([mean, std], axis=-1)

        def val_apply(processor_params, value_params, obs):
            return (val.apply(processor_params, value_params, obs)
                    + val.apply(processor_params, value_params, mirror(obs))) / 2

        return nets.replace(policy_network=networks.FeedForwardNetwork(init=pol.init, apply=pol_apply),
                            value_network=networks.FeedForwardNetwork(init=val.init, apply=val_apply))

    return make
