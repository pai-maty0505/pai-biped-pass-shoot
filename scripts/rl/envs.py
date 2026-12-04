"""学習の環境の一覧と、学習の進み具合の 1 行の表示。"""

import run_env
import run_kick_env

ENVS = {
    "run": (run_env.default_config, run_env.Run),
    "run_kick": (run_kick_env.default_config, run_kick_env.RunKick),
}


def config(name, level):
    return ENVS[name][0](level)


def make(name, cfg):
    return ENVS[name][1](cfg)


def set_path(cfg, path, value):
    """"a.b.c" の形の名前で設定を上書きする。"""
    *head, last = path.split(".")
    for k in head:
        cfg = cfg[k]
    cfg[last] = value


def summary(name, rec):
    L = max(rec.get("eval/avg_episode_length", 1), 1)
    s = (f"{rec['step'] / 1e6:6.1f} M 回  {rec['sec'] / 60:5.1f} 分  評価の報酬 {rec.get('eval/episode_reward', 0):7.2f}"
         f"  エピソードの長さ {L:6.1f}  速さのずれ {rec.get('eval/episode_vel_err', 0) / L:.2f} m/s"
         f"  両足が空中 {rec.get('eval/episode_flight', 0) / L * 100:.1f} %"
         f"  両足が床 {rec.get('eval/episode_double', 0) / L * 100:.1f} %")
    if name == "run_kick":
        n = max(rec.get("eval/episode_kick_scheduled", 0), 1e-6)
        good = rec.get("eval/episode_kick_good", 0)
        s += (f"  予定 {n:.2f} 回：蹴る足で当てた {good / n * 100:.0f} %"
              f"  ほかで触れた {rec.get('eval/episode_kick_bad', 0) / n * 100:.0f} %"
              f"  向き 10° 以内 {rec.get('eval/episode_kick_dir_ok', 0) / n * 100:.0f} %"
              f"  横のずれ {rec.get('eval/episode_kick_lat_err', 0) / max(good, 1e-6) * 100:.1f} cm")
    return s
