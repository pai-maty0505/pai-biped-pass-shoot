#!/bin/bash
# 受け手 recv8：蹴る 1 歩を直前（0.8 秒前）に決める recv7 から、前・横から来る速いボール（〜2.6 m/s）とシュートの向きの正確さを足す（11/06）。
# 表の試しで、シュートの向きのずれは σ 約 11°。前・横のボールの学習は 1.2 m/s までだったが、実際のパスは 2.5 m/s 前後で着く
cd "$(dirname "$0")/../.."
exec scripts/rl/run_train.sh recv8 --env run_kick --level 2 --init models/recv7/params.pkl --steps 200e6 --set 'aim_start=true' 'ball_behind_p=0.5' 'ball_side_p=0.5' 'ball_come_behind=[1.4, 3.0]' 'ball_v=[0.3, 2.6]' 'ball_v_side=[0.3, 2.6]' 'ball_v_behind=[0.3, 3.0]' 'ball_v_cap=8.0' 'ball_x=[0.0, 0.6]' 'ball_y=0.14' 'head_move=true' 'kick_lead=0.8' 'kick_steer_p=0.05' 'kick_vx=[0.8, 1.6]' 'kick_vy=[-0.3, 0.3]' 'kick_wz=[-0.3, 0.3]' 'naconmax=65536' 'obs_err=[0.02, 0.08]' 'push_force=[10.0, 80.0]' 'reward_config.scales.ball_speed=15.0' 'reward_config.scales.ball_dir=80.0' 'reward_config.sigma_dir=0.003' 'reward_config.scales.post_ang_vel=-1.0' 'reward_config.scales.post_orient=-40.0'
