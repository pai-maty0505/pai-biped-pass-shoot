#!/bin/bash
# 出し手 pass12：止まって（その場で足踏みして）止まったボールを蹴る（11/06、issue #13 の二度当たりをなくす）。pass9 の設定から、
# 前へ進む指令を 0〜0.4 m/s、蹴る時を 0〜0.2 m/s に、ボールは止まったものだけ、置く所は足の届く範囲に変えた
cd "$(dirname "$0")/../.."
exec scripts/rl/run_train.sh pass12 --env run_kick --level 2 --init models/pass9/params.pkl --steps 200e6 --set 'aim_start=true' 'ball_side_p=0.5' 'head_move=true' 'kick_steer_p=0.05' 'kick_vt=[1.5, 6.5]' 'kick_vt_obs=true' 'lift_tol=0.01' 'push_force=[10.0, 80.0]' 'reward_config.scales.ball_lift=-400.0' 'reward_config.scales.ball_speed=0.0' 'reward_config.scales.ball_vt=10.0' 'reward_config.scales.ball_vt_lin=10.0' 'reward_config.scales.post_ang_vel=-1.0' 'reward_config.scales.post_orient=-40.0' 'vx=[0.0, 0.4]' 'kick_vx=[0.0, 0.2]' 'kick_vy=[-0.1, 0.1]' 'moving_p=0.0' 'ball_x=[0.15, 0.45]' 'ball_y=0.1' 'vy=[-0.15, 0.15]' 'kick_wz=[-0.3, 0.3]'
