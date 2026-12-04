#!/usr/bin/env python3
"""方策を PPO で学習する（Brax の PPO、GPU）。方策と価値は左右対称（sym_net.py）。

    .venv/bin/python scripts/rl/train.py --env run --name run1 --level 1 --steps 200e6           # 段階 1：走る
    .venv/bin/python scripts/rl/train.py --env run --name run2 --level 2 --init models/run1/params.pkl

結果：models/<name>/params.pkl（最後）・params_<回数>M.pkl（評価ごと）・config.json、logs/train_<name>.jsonl
"""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np


def _device_put_replicated(x, devices):
    """JAX 0.11 で無くなった jax.device_put_replicated の代わり（Brax 0.14.2 が使う。soccer と同じ）。"""
    return jax.tree.map(lambda a: jax.device_put(jp.stack([a] * len(devices))), x)


try:
    jax.device_put_replicated
except AttributeError:
    jax.device_put_replicated = _device_put_replicated

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brax.io import model as brax_model  # noqa: E402
from brax.training.agents.ppo import train as ppo  # noqa: E402
from mujoco_playground import wrapper  # noqa: E402
from mujoco_playground.config import locomotion_params  # noqa: E402

import envs  # noqa: E402
import run_env  # noqa: E402
import sym_net  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def ppo_params(cfg, steps, n_envs, n_evals):
    p = locomotion_params.brax_ppo_config("T1JoystickFlatTerrain")
    p.num_timesteps = int(steps)
    p.num_envs = n_envs
    p.num_evals = n_evals
    p.episode_length = cfg.episode_length
    params = dict(p)
    net = dict(params.pop("network_factory"))
    num_eval_envs = params.pop("num_eval_envs", 128)
    return params, net, num_eval_envs


def widen(params, n_state, n_extra, n_priv_base, n_priv_extra):
    """走る方策の重み → 走って蹴る方策の重み（soccer と同じ考え方）。観測の並びは、
    方策：[走る n_state, 足した n_extra]、価値：[走る n_state, 足した n_extra, 走るの残り n_priv_base, 価値だけ n_priv_extra]。
    足した入力の重みは 0、正規化は平均 0・ばらつき 1 で始める。"""
    norm, pol, val = params
    ns, ne, nb, npe = n_state, n_extra, n_priv_base, n_priv_extra

    def ins(a, fill):
        a = np.asarray(a)
        pad = lambda n: np.full((n,) + a.shape[1:], fill, a.dtype)
        if a.shape[0] == ns:
            return np.concatenate([a, pad(ne)])
        assert a.shape[0] == ns + nb, a.shape
        return np.concatenate([a[:ns], pad(ne), a[ns:], pad(npe)])

    cnt = float(int(norm.count.hi) * 2 ** 32 + int(norm.count.lo)) if hasattr(norm.count, "lo") else float(norm.count)
    norm = norm.replace(mean={k: jp.asarray(ins(v, 0.0)) for k, v in norm.mean.items()},
                        std={k: jp.asarray(ins(v, 1.0)) for k, v in norm.std.items()},
                        summed_variance={k: jp.asarray(ins(v, cnt)) for k, v in norm.summed_variance.items()})
    pol = jax.tree_util.tree_map(lambda x: x, pol)
    val = jax.tree_util.tree_map(lambda x: x, val)
    pol["params"]["hidden_0"]["kernel"] = jp.asarray(ins(pol["params"]["hidden_0"]["kernel"], 0.0))
    val["params"]["hidden_0"]["kernel"] = jp.asarray(ins(val["params"]["hidden_0"]["kernel"], 0.0))
    return norm, pol, val


def finite(params):
    return all(bool(np.all(np.isfinite(np.asarray(x)))) for x in jax.tree_util.tree_leaves(params)
               if np.issubdtype(np.asarray(x).dtype, np.floating))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="run", choices=sorted(envs.ENVS))
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=float, default=200e6)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--evals", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--init", help="続けて学習する重み")
    ap.add_argument("--from_run", help="走る方策の重み（観測を足した分を継ぎ足して始める。--env run_kick の時）")
    ap.add_argument("--grow", help="蹴る方策の重み（観測の最後に足した --grow_n 個の分を継ぎ足して始める。速さの目標を足した時。P1）")
    ap.add_argument("--grow_n", type=int, default=1)
    ap.add_argument("--set", nargs="*", default=[], help="設定の上書き（例：reward_config.scales.flight=5）")
    ap.add_argument("--no_sym", action="store_true", help="方策を左右対称にしない（比べるため）")
    args = ap.parse_args()

    cfg = envs.config(args.env, args.level)
    for kv in args.set:
        k, v = kv.split("=", 1)
        envs.set_path(cfg, k, json.loads(v))
    cfg.naconmax = 16 * args.envs
    env, eval_env = envs.make(args.env, cfg), envs.make(args.env, cfg)
    randomize = functools.partial(run_env.domain_randomize, env=env)
    params, net, num_eval_envs = ppo_params(cfg, args.steps, args.envs, args.evals)

    out = ROOT / "models" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"env_name": args.env, "env": cfg.to_dict(), "ppo": params,
                                                 "network": net, "sym": not args.no_sym, "seed": args.seed,
                                                 "init": args.init, "from_run": args.from_run, "grow": args.grow}, indent=1, default=str))
    restore = brax_model.load_params(args.init) if args.init else None
    if args.from_run:
        o = env.reset(jax.random.PRNGKey(0)).obs
        base = envs.make("run", envs.config("run", 1)).reset(jax.random.PRNGKey(0)).obs
        ns, nps = base["state"].shape[0], base["privileged_state"].shape[0]
        ne = o["state"].shape[0] - ns
        restore = widen(brax_model.load_params(args.from_run), ns, ne, nps - ns, o["privileged_state"].shape[0] - nps - ne)
    if args.grow:
        # 方策：[元の state, 足した n]。価値：[元の state, 足した n, 元の価値だけの残り]（観測の作り方で、足した分は state の最後に入る）
        o = env.reset(jax.random.PRNGKey(0)).obs
        ns = o["state"].shape[0] - args.grow_n
        nb = o["privileged_state"].shape[0] - args.grow_n - ns
        restore = widen(brax_model.load_params(args.grow), ns, args.grow_n, nb, 0)
    log_path = ROOT / "logs" / f"train_{args.name}.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    log = open(log_path, "w")
    t0 = time.time()

    def progress(step, metrics):
        rec = {"step": int(step), "sec": round(time.time() - t0, 1)}
        rec.update({k: float(v) for k, v in metrics.items() if k.startswith("eval/")})
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(envs.summary(args.env, rec), flush=True)

    def save(step, make_policy, policy_params):
        """重みに壊れた値（nan）があれば保存しない（前の良い重みを残す）。評価ごとの重みも別の名前で残す。"""
        if not finite(policy_params):
            print(f"{step / 1e6:6.1f} M 回：重みに nan があるので保存しない", flush=True)
            return
        brax_model.save_params(str(out / "params.pkl"), policy_params)
        brax_model.save_params(str(out / f"params_{int(step / 1e6):04d}M.pkl"), policy_params)

    factory = sym_net.factory(env, net, sym=not args.no_sym)
    _, policy_params, _ = ppo.train(
        environment=env,
        eval_env=eval_env,
        **params,
        network_factory=factory,
        num_eval_envs=num_eval_envs,
        seed=args.seed,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        randomization_fn=randomize,
        progress_fn=progress,
        policy_params_fn=save,
        restore_params=restore,
    )
    if finite(policy_params):
        brax_model.save_params(str(out / "params.pkl"), policy_params)
    print(f"終わり：{(time.time() - t0) / 60:.1f} 分。{out / 'params.pkl'}", flush=True)


if __name__ == "__main__":
    main()
