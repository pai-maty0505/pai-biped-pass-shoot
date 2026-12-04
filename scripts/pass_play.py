#!/usr/bin/env python3
"""パスとシュート（第 3 の目標、README P.）：2 台の T1 が、走りながらパスを出し、受けた方がシュートしてゴールに入れる。

  ・出し手（1 台目、名前の前置きなし）は、前に止まっているボールへ走り、走りながら、受け手の走る先を狙って蹴る
  ・受け手（2 台目、前置き b_）は、ゴールの方へ走り、パスを目で測って、第 2 の目標（シュート）と同じ計画で受けてゴールへ蹴り込む
  ・足はどちらも向きで選ぶ：受け手が出し手の右にいれば、出し手は右足、受け手は左足（ボールは左から来る）。場面とその左右反転を組で試す
  ・1 台分の頭脳（目・計画・蹴る・記録）は Agent。中身は play.run と同じ（P0 は今の方策 kick5b と今の計画のまま試す）
  ・ボールは 2 台とも目で測る。ゴールの位置と、味方の位置・速さは分かっているとする（伝え合える）

    .venv/bin/python scripts/pass_play.py --name kick5b --random 12 --seed 1
    .venv/bin/python scripts/pass_play.py --name kick5b --random 12 --seed 1 --mirror_scene --phase0 0.5
    .venv/bin/python scripts/pass_play.py --name kick5b --random 12 --seed 1 --only 0 --video
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import play as P  # noqa: E402
from play import rot  # noqa: E402

t1, vz, pl = P.t1, P.vz, P.pl
ROOT = P.ROOT
B = "b_"                                   # 受け手（2 台目）の名前の前置き
MIN_GAP = 0.6                              # 2 台の胴の間をこれより近づけない（体の当たり判定は足の裏どうししかないので、距離で判定する）
PASS_TOL = float(__import__("os").environ.get("PASS_TOL", 0.4))                            # 出し手の胴の向き（＝蹴る向き）を、狙う所の左右これだけ（m）の内に向ける
PASS_V_EST = 6.0                           # 狙う所を決める時に見込むパスの平均の速さ（kick5b の蹴ったボールは約 6〜7 m/s。issue #15）
V_AFTER_PASS = 0.6                         # パスの後に出し手が走る速さ
DEBUG_ST = __import__("os").environ.get("PASS_DEBUG_ST", "0") == "1"   # 調べるためだけ
PASS_V0 = (3.7, 4.4)                       # 出し手の蹴り出しの速さの範囲（約 4 m/s に決めた。11/04）
PASS_V_END = (0.4, 1.3)                    # 受け手の蹴る足の前に着く時の速さ（第 2 の目標で決められた範囲）
VT_MAP = (float(__import__("os").environ.get("PASS_VT_A", 0.62)), float(__import__("os").environ.get("PASS_VT_B", 1.82 if t1.BALL_SHELL else 1.68)))                      # 蹴りたい速さ v → 方策に渡す目標：(v − b) / a（pass3 の評価で 実際 ≒ 0.62 × 目標 + 1.48。パスの場面では
                                           # さらに 0.33 m/s 強かった（96 回の中央）ので b = 1.81。その後、受け手へ本当のパスを伝えると 0.21 m/s 弱かったので 1.68。P2）
PASS_HEAD_BIAS = 10.5                      # パスの場面で、出し手の胴は蹴る時に狙いより前（ゴール側）へ平均 7.3° 向いていた（96 回の中央）。その分、狙いを戻す
                                           # （7.3 で戻しても、まだ 2.5° 前へ向いた。10.5 で 1.5°。P2）
if t1.BALL_SHELL:
    PASS_HEAD_BIAS = 0.0                   # 中が空のボール（11/04）では、差し引かない方が合った（10.5 で −5.7°、4 で −2.0°、0 で ＋0.7°）
PASS_HEAD_BIAS = float(__import__("os").environ.get("PASS_HEAD_BIAS", PASS_HEAD_BIAS))
# 出し手の胴が蹴る 1 歩で回る量は、0.3 秒前のボールの横の位置で決まっていた（r8 の記録 16 回：回る量 ≒ B − K × 蹴る足の外側へのボールのずれ、
# 相関 0.86、残り σ 1.1°）。K > 0 なら、決まった PASS_HEAD_BIAS の代わりに、その時のずれから見込んだ分を差し引く（11/06）
PASS_ROT_K = float(__import__("os").environ.get("PASS_ROT_K", 0.0))   # °/m
PASS_ROT_B = float(__import__("os").environ.get("PASS_ROT_B", 15.5))  # °
# 出し手が胴を寄せる時の、蹴る足の外側へのボールの横の狙い（m）。蹴る 0.3 秒前のずれが 0.09 m だとパスが 0.23 m/s 弱く前へ 5° それ、
# 0.20 m だと 0.18 m/s 強く後ろへ 3° それた。0.15 m 前後で計画どおり（r8・r9 の記録。11/06）
PASS_LAT_TGT = float(__import__("os").environ.get("PASS_LAT_TGT", t1.FOOT_Y))
# 胴の向きの差し引きを、蹴る速さの目標で変える（°/(m/s)）。pass9 の場面では、向きのずれ ≒ 3.58 × 目標 − 8.0°（目標 2.24 m/s で 0、
# 速く蹴るほど前へ）だった（144 場面。11/06）
PASS_HEAD_BIAS_VT = float(__import__("os").environ.get("PASS_HEAD_BIAS_VT", 0.0))
PASS_HEAD_VT0 = float(__import__("os").environ.get("PASS_HEAD_VT0", 2.24))
# 蹴る速さの目標を、出し手の走り込みの速さの指令で差し引く（パスの速さ/(走る指令 m/s)）。pass9 の場面では、
# 速さのずれ ≒ 1.31 ×（走る指令 − 1.5）だった（走り込みが遅いほど弱い。288 場面。11/06）
PASS_VT_RUN = float(__import__("os").environ.get("PASS_VT_RUN", 0.0))
PASS_VT_RUN0 = 1.5
PASS_RUNUP_ROT = float(__import__("os").environ.get("PASS_RUNUP_ROT", PASS_HEAD_BIAS))   # 相手に合わせるパスで、助走の線を受け手の側へ回す角（°。11/06）
PASS_HEAD_BIAS_THRU = float(__import__("os").environ.get("PASS_HEAD_BIAS_THRU", 0.0))   # スルーパスの時（斜め前へ蹴る。測ってから決める）
VT_CLIP = tuple(float(x) for x in __import__("os").environ.get("PASS_VT_CLIP", "2.0,4.5").split(","))   # 方策に渡す目標の範囲（pass4 は 2.5〜6.5）
PASS_V0_THRU = (5.0, 6.8)                  # スルーパス（P2-B）：蹴り出しの速さの範囲（約 6 m/s）
THRU_STOP = __import__("os").environ.get("THRU_STOP", "0") == "1"   # スルーパス：ボールを M で止める（受け手は止まったボールを蹴る。試しただけ。
                                           # 11/04 に「スルーパスはボールが 1.5 m/s 以上で転がっている」と決めたので使わない）
THRU_WAIT = 0.3                            # その時、ボールが止まってから受け手が蹴る 1 歩の真ん中まで、少なくともこれだけ
THRU_V_MAX = float(__import__("os").environ.get("THRU_V_MAX", 0.6))                          # スルーパス：受け手はボールがこれより遅い 1 歩だけを選ぶ
PASS_V_END_THRU = (1.2, 2.2)               # スルーパス：受け手の蹴る 1 歩の時のボールの速さ（止まりかけ、シューターが追いつく）
TELL_T = 0.16                              # 出し手は、当ててこれだけ後のボールの本当の向き・速さ・位置を受け手へ伝える（自分の目で見た分の誤差つき。P2）
TELL_ERR = (1.0, 0.1, 0.05)                # 伝える向き（°）・速さ（m/s）・位置（m）の誤差の大きさ（σ）
TELL = __import__("os").environ.get("PASS_TELL", "1") == "1"
PASS_X_OFF = float(__import__("os").environ.get("PASS_X_OFF", 0.0))    # 出し手の X_OFF（11/05）。0.28 だと蹴る 1 歩の始まりにボールが 0.73 m 先
                                           # （学習は約 0.41 m。学習ではボールを指令の速さで見込んで置くが、実際は約 15 % 速く走るので近くなる）で、
                                           # 足を伸ばして振りの遅い所で当て、単体で測った速さより約 0.55 m/s 強く蹴った。0.0 で 0.44 m・ずれ +0.07
KICK_TRACE = __import__("os").environ.get("KICK_TRACE", "0") == "1"
CLOSE_SHOTS = __import__("os").environ.get("CLOSE_SHOTS", "")   # 寄りの絵の保存先（受け手が蹴る瞬間と、ゴールラインを越える所。11/06）
CONTACT_TRACE = __import__("os").environ.get("CONTACT_TRACE", "0") == "1"   # 調べるためだけ：ボールの当たりを細かく記録する（11/06）
OBS_TRACE = __import__("os").environ.get("OBS_TRACE", "0") == "1"   # 調べるためだけ：受け手の目の測り間違いと、ボールの隠れ方を記録する（11/05）   # 調べるためだけ：出し手の蹴る 1 歩の前後の観測・胴の速さ・ボールを記録する（11/05）
KF_RECV = __import__("os").environ.get("KF_RECV", "1") == "1"   # 受け手は、物理のカルマンフィルタ（予測 ＋ 目の観測）でボールを見定める（11/04）


# 相手に合わせるパス（11/05）：A・B の決め打ちの速さをやめ、受け手が蹴る足の前に約 1.5 m/s で転がって着く速さを、受け手までの道のりで決める
# （近ければ遅く近くへ、遠ければ速く前方へ）
PASS_V0_ALL = tuple(float(x) for x in __import__("os").environ.get("PASS_V0_ALL", "2.4,5.9").split(","))   # 出し手が実際に出せる速さ（pass6：目標 2.5〜6.5 → 実際 2.4〜5.9）
PASS_V0_PLAN = tuple(float(x) for x in __import__("os").environ.get("PASS_V0_PLAN", "0,0").split(","))   # 場面の中で出し手が計画する時だけの速さの範囲（0,0 なら PASS_V0_ALL。11/06）
PASS_V_END_ALL = tuple(float(x) for x in __import__("os").environ.get("PASS_V_END_ALL", "1.0,2.0").split(","))                # 受け手の蹴る 1 歩の時のボールの速さ（1.0 m/s 以上で転がっている。11/04 の決まりを遠いパスに）
ADAPT_NEAR_D = 5.0                         # これより近い相手へのパスは、着く時 0.3 m/s 以上でよい（11/05 に決めた。受け手が間に合う 2.4 秒以上かけると、
ADAPT_NEAR_V_LO = 0.3                      # 4 m のパスは約 0.65 m/s で着き、1.0 m/s 以上は守れない）
PASS_V_END_AIM = float(__import__("os").environ.get("PASS_V_END_AIM", 1.5))                       # その中で、この速さに最も近い 1 歩を選ぶ
ADAPT_LAT_DEG = 55.0                       # パスの向きと受け手の走る向きの角がこれより浅い時は、ボールが蹴る足の線を横切る 1 歩を選ぶ（スルーパスと同じ）
ADAPT_R_SPEED = (1.7, -2.5)                # 場面を作る時の受け手の位置の見込み：x ≒ 1.7 × 時刻 − 2.5（R3・R4 の試しから）
ADAPT_T_KICK = 3.8                         # 場面を作る時の、出し手が蹴る時刻の見込み
ADAPT_T_MIN = 2.4                          # パスが着くまでの時間の下限。受け手はパスが出て 0.3 秒後に見定め、さらに 1.6 秒（LEAD）より前に蹴る 1 歩を決めるので、
                                           # 1 歩の真ん中まで約 2.1 秒かかる（r6_1 では 1.7〜2.2 秒で着く近いパスが 1/34 しか成功しなかった）
ADAPT_T_MIN_PLAN = float(__import__("os").environ.get("ADAPT_T_MIN_PLAN", ADAPT_T_MIN))   # 場面の中で出し手が計画する時の下限（場面を作る時は ADAPT_T_MIN のまま。
                                           # 受け手の RECV_LEAD を短くした時に下げると、近いパスを速く出せる。11/06）
# あらゆるケースの確かめ（11/06）：パスの向きと受け手の走る向きの角（°。スルーパス 10〜30・斜め前 30〜60・横 60〜100）と、
# ボールの置き場所（受け手の通り道からの横 s・前 xK、m）の範囲
ADAPT_ANG = tuple(float(x) for x in __import__("os").environ.get("ADAPT_ANG", "25,95").split(","))
ADAPT_S = tuple(float(x) for x in __import__("os").environ.get("ADAPT_S", "2.5,8.0").split(","))
ADAPT_XK = tuple(float(x) for x in __import__("os").environ.get("ADAPT_XK", "0.0,9.0").split(","))
# 受け手が蹴る 1 歩を決めるのは、その 1 歩が始まるこれだけ前（秒。学習の kick_lead と同じにする）。短いほど、パスが出てから
# 新しい見込みで合わせ直せる（recv7 は 0.8 秒で学習。11/06）
RECV_LEAD = float(__import__("os").environ.get("RECV_LEAD", 1.6))
# 受け手は、蹴る 1 歩がまだ遠い間は、ゴールの向きからこれだけ（°）まで胴を回して斜めに走り、目で測ったボールの来る所へ寄る
# （ゴールを向いたまま前へ走る速さだけでは、パスの速さのずれ ±0.3 m/s を吸収できなかった。11/06）。蹴る 1 歩の真ん中の
# RECV_RUN_T1 秒前から RECV_RUN_T0 秒前にかけて、ゴールの向きの範囲へ戻す。0 なら前のやり方
RECV_RUN_WIN = float(__import__("os").environ.get("RECV_RUN_WIN", 0.0))
RECV_RUN_T0, RECV_RUN_T1 = (float(x) for x in __import__("os").environ.get("RECV_RUN_T", "1.2,2.2").split(","))
# 受け手の胴の向きの範囲を、ゴールのポストの内側からこれだけ内にする。シュートの向きは蹴る時の胴の向きでほぼ決まる（係数 1.05、相関 0.73）ので、
# 範囲が広いとポストの近くを向いたまま蹴って外れた。11/06
# 遠いパス（道のり RECV_FAR_D m 以上）は、別の方策 RECV_FAR_NAME と蹴る 1 歩を決める時間 RECV_FAR_LEAD で受ける。直前に決める recv8 は近いパスが得意（64/72）だが、
# 遠い速いパスで胴が回ってシュートが外れ（30/72）、早めに決める recv5 は遠いパスが得意（63/72）。出し手が予定を伝えた時に切り替える。11/07
RECV_FAR_NAME = __import__("os").environ.get("RECV_FAR_NAME", "")
RECV_FAR_D = float(__import__("os").environ.get("RECV_FAR_D", 5.5))
RECV_FAR_LEAD = float(__import__("os").environ.get("RECV_FAR_LEAD", 1.6))
# 1 なら、遠いか近いかを受け手が自分の両目で決める：出し手が予定を決めた時の、目（ステレオ）で測ったボールまでの距離が RECV_FAR_SEEN m 以上なら遠いパス。
# 0 なら、出し手が伝えたパスの道のり（RECV_FAR_D）で決める。ユーザーの案。11/07
RECV_FAR_SEEN = float(__import__("os").environ.get("RECV_FAR_SEEN", 0.0))
# 0 より大きければ、遠いか近いかを、パスが出て 0.25 秒後にカルマンフィルタが見定めたボールの速さ（m/s）で決める。目で測ったボールまでの距離は、出し手の場所で
# 変わるので遠い・近いを分けられなかった（斜め後ろから遠い 4〜8 m、斜め前から近い 8〜11 m）が、パスの速さなら分かれる
RECV_FAR_V = float(__import__("os").environ.get("RECV_FAR_V", 0.0))
# 蹴る 1 歩を決めた後も、カルマンフィルタが予測する「蹴る 1 歩の真ん中のボールの所」に合わせて、前へ走る速さをこれだけ（m/s）まで直し続ける。
# 0 なら決めた時の速さのまま。横と向きは前から直し続けている。11/07
RECV_KF_VX = float(__import__("os").environ.get("RECV_KF_VX", 0.0))
# 1 なら、受け手は追いつく所を解いて走る：カルマンフィルタのボールの速さと向きから、蹴る 1 歩の真ん中のボールの所を予測し、その時に胴が
# いるべき所までの道のり ÷ 残りの時間を、走る向きと速さの指令にする（ユーザーの案。0 なら前からのやり方：前の速さと、横のずれに比例した横の速さ）。11/07
RECV_INTERCEPT = bool(int(__import__("os").environ.get("RECV_INTERCEPT", 0)))
RECV_DV = float(__import__("os").environ.get("RECV_DV", 0.35))   # 受け手が蹴る 1 歩を決めてよい、要る速さと今の速さの差（m/s。決めた後は RECV_KF_VX の分だけ直せる。11/07）
RECV_FAR_SIG = float(__import__("os").environ.get("RECV_FAR_SIG", 0.0))   # >0：カルマンフィルタの速さの見定めの幅（σ m/s）がこれより細くなるまで、遠い近いを決めない（11/07）
RECV_EYES = int(__import__("os").environ.get("RECV_EYES", 0))   # 1：パスが出た後は連絡を使わず、受け手の目とカルマンフィルタだけでボールを見定める（PASS_TELL=0 と使う。11/07）
RECV_FAR_INV = int(__import__("os").environ.get("RECV_FAR_INV", 0))   # 1：遠いパスの受け方で走り出し、見定めた速さが RECV_FAR_V より遅ければ近いパスの受け方へ戻す（11/07）
FAR_POLICY = [None]
RECV_AIM_MARGIN = float(__import__("os").environ.get("RECV_AIM_MARGIN", P.AIM_MARGIN))
P.AIM_MARGIN = RECV_AIM_MARGIN
# 出し手は走り込まず、ボールのすぐ後ろで止まって（その場で足踏みして）蹴る（pass12。走ると、弱いパスに次の一歩が当たった。issue #13・#14。11/06）。
# PASS_STAND_X は胴からボールまでの前の間合い（学習の ball_x の真ん中あたり）
PASS_STAND = bool(int(__import__("os").environ.get("PASS_STAND", 0)))
PASS_STAND_X = float(__import__("os").environ.get("PASS_STAND_X", 0.30))
# 蹴る 1 歩を決める時の、ボールの横のずれの上限（m）。その場で向きを変えると足とボールの横の関係がずれ、12 cm ずれたまま蹴るとパスの向きが
# 約 20° 外れた（h4）。待ちすぎると斜め前からの近いパスに間に合わないので（h5）、いつもの時刻から PASS_STAND_WAIT 秒待ったら、いつもの上限（lat_commit）に戻す。
# PASS_STAND_K・PASS_STAND_VY は待つ間の横のずれ → 横の速さの強さと上限（学習の vy の範囲）
PASS_STAND_LAT = float(__import__("os").environ.get("PASS_STAND_LAT", 0.07))
PASS_STAND_WAIT = float(__import__("os").environ.get("PASS_STAND_WAIT", 0.6))
PASS_STAND_K = float(__import__("os").environ.get("PASS_STAND_K", 3.0))
PASS_STAND_VY = float(__import__("os").environ.get("PASS_STAND_VY", 0.15))
# 止まって蹴る時に狙う、蹴る足の線の外側へのボールのずれ（m）。弱いパスの向きは、ボールが線の外側 2〜14 cm なら ±2° に収まるが、
# 線より内側だと 20° 以上外れた（h4〜h6 の 432 場面）。真ん中の 0 を狙うと、この崖のすぐ横で蹴ることになる。11/06
PASS_STAND_OUT = float(__import__("os").environ.get("PASS_STAND_OUT", 0.0))
# 弱いパスと強いパスで、止まって蹴る時の狙いを分ける。外側へ寄せると弱いパスの向きは安定するが、強いパスは足を横へ開いて蹴ることになり、
# 両足が床に着く時間が延びた（外へ 8.5 cm で pass_no_double の通過が 99 % → 65 %。h9）。目標の速さが PASS_WEAK_VT より遅い時だけ、
# 外へ PASS_WEAK_OUT 寄せ、横のずれが PASS_STAND_LAT に入るのを待ち、胴の向きの差し引きも弱いパス用（PASS_WEAK_BIAS・PASS_WEAK_BIAS_VT）にする。0 なら分けない
PASS_WEAK_VT = float(__import__("os").environ.get("PASS_WEAK_VT", 0.0))
PASS_WEAK_OUT = float(__import__("os").environ.get("PASS_WEAK_OUT", 0.0))
PASS_WEAK_BIAS = float(__import__("os").environ.get("PASS_WEAK_BIAS", 0.0))
PASS_WEAK_BIAS_VT = float(__import__("os").environ.get("PASS_WEAK_BIAS_VT", 0.0))
PASS_STRONG_K = float(__import__("os").environ.get("PASS_STRONG_K", 1.0))
ADAPT_D = tuple(float(x) for x in __import__("os").environ.get("ADAPT_D", "3,10").split(","))   # 場面の道のりの目安の範囲


PLAN_COMMIT_T = 0.3                        # 受け手は、パスが出た（出し手が当たった時刻が伝わった）これだけ後から、予定で蹴る 1 歩を決めてよい
KICK_T_AIR, KICK_A_SLIDE, KICK_ROLL_RATIO, KICK_A_ROLL = 0.2, 2.6, 0.6, 0.82
if t1.BALL_SHELL:
    # ボールを中が空の球にした（11/04）：跳ねるのは計算できないので入れず、物理の式だけで決める。蹴り出したボールは滑る摩擦
    # （0.8 × 重力 ＝ 7.85 m/s²）で遅くなり、速さが 3/5 になると転がり始め、転がりの減速 0.643 m/s² で遅くなる
    KICK_T_AIR, KICK_A_SLIDE, KICK_ROLL_RATIO, KICK_A_ROLL = 0.0, 0.8 * 9.81, t1.KICK_ROLL_RATIO, t1.ROLL_DECEL
# 蹴ったボールの動き（pass3 のパスを測って合わせた。P2）：最初の 0.2 秒はほぼそのまま、その後は滑って毎秒 2.6 m/s ずつ遅くなり、
# 速さが 6 割になると転がり始め、毎秒 0.82 m/s ずつ遅くなる。外から転がしたボール（0.76 m/s²）と違い、蹴ったボールは初めに大きく減る
KICK_ROLL_T = 1.0                          # 蹴ってこれだけ後からは転がっているので、目で測った道筋（一定の減速）を使う


def kicked_ball(v0, tau):
    """蹴り出しの速さ v0 のボールが、蹴って tau 秒後に進んだ距離と速さ。"""
    vr = KICK_ROLL_RATIO * v0
    ts = KICK_T_AIR + (v0 - vr) / KICK_A_SLIDE
    if tau <= 0:
        return 0.0, v0
    if tau <= KICK_T_AIR:
        return v0 * tau, v0
    if tau <= ts:
        tt = tau - KICK_T_AIR
        return v0 * KICK_T_AIR + v0 * tt - 0.5 * KICK_A_SLIDE * tt ** 2, v0 - KICK_A_SLIDE * tt
    ss = v0 * KICK_T_AIR + (v0 ** 2 - vr ** 2) / (2 * KICK_A_SLIDE)
    tt = min(tau - ts, vr / KICK_A_ROLL)
    return ss + vr * tt - 0.5 * KICK_A_ROLL * tt ** 2, max(vr - KICK_A_ROLL * tt, 0.0)


# 速さの換算の表（パスの速さ:方策に渡す目標,...）。止まって蹴る pass12 は 1 本の直線に乗らなかったので、測った値を線で結ぶ（11/06）
PASS_VT_TABLE = [tuple(float(y) for y in x.split(":")) for x in __import__("os").environ.get("PASS_VT_TABLE", "").split(",") if x]


def vt_for(v):
    a, b = VT_MAP
    if PASS_VT_TABLE:
        vs, vts = zip(*PASS_VT_TABLE)
        return float(np.clip(np.interp(v, vs, vts), *VT_CLIP))
    return float(np.clip((v - b) / a, *VT_CLIP))


TURN_BACK_T = 2.0                          # パスの後、これだけ経ったら出し手はゴールの向きへ戻る（蹴った後 2 秒の安定を見るため）


def build_two(goal):
    """出し手（前置きなし）・受け手（b_）・ボール・ゴール・両方の目。"""
    spec = t1.build_spec(ball=True, leg_ball=True)
    P.add_goal(spec, goal)
    vz.add_eyes(spec)
    sb = t1.build_spec(ball=False, leg_ball=True)
    vz.add_eyes(sb)
    spec.worldbody.add_frame().attach_body(sb.worldbody.bodies[0], B, "")
    spec.delete(spec.material("groundplane"))
    spec.delete(spec.texture("groundplane"))
    spec.add_texture(name="grass", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.20, 0.45, 0.20], rgb2=[0.18, 0.40, 0.18], width=300, height=300)
    spec.add_material(name="groundplane", textures=["", "grass"], texuniform=True, texrepeat=[4, 4], reflectance=0.0)
    spec.worldbody.add_light(pos=[1.5, 0, 6], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = max(1600, vz.EYE_W), max(900, vz.EYE_H)   # 目の画像（2K）も描けるように
    return t1.compile_spec(spec)


class PrefixKickController(P.VisionKickController):
    """名前の前置き（2 台目は b_）つきのロボットの制御。観測の胴の回る速さは、そのロボットの自由な関節から読む。"""

    def __init__(self, m, policy, cfg, prefix="", freq=P.FREQ):
        self.prefix = prefix
        super().__init__(m, policy, cfg, freq)
        tm = t1.build_model()
        names = [mujoco.mj_id2name(tm, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(t1.ACT0, t1.ACT0 + t1.N_ACT)]
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n) for n in names])
        tj = [m.actuator_trnid[a][0] for a in self.act]
        self.qadr = np.array([m.jnt_qposadr[j] for j in tj])
        self.dadr = np.array([m.jnt_dofadr[j] for j in tj])
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "Trunk")
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + n) for n in t1.FEET]
        j = m.body_jntadr[self.trunk]
        self.root_q, self.root_v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])

    def base_obs(self, d):
        R = d.xmat[self.trunk].reshape(3, 3)
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        rv = self.root_v
        return np.hstack([grav, d.qvel[rv + 3:rv + 6], d.qpos[self.qadr] - self.ctrl0, d.qvel[self.dadr] * 0.1, self.last_act, self.cmd,
                          np.cos(2 * np.pi * self.phase), np.sin(2 * np.pi * self.phase), self.cfg.duty, self.freq])


class PrefixEyes(vz.Eyes):
    def __init__(self, m, prefix=""):
        super().__init__(m)
        self.prefix = prefix
        self.cam = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, prefix + n) for n in ("left_eye", "right_eye")}

    def look(self, d):
        # 目の名前だけ前置きつきにして、Eyes.look と同じことをする
        imgs = {}
        for n in ("left_eye", "right_eye"):
            self.r.update_scene(d, camera=self.cam[n])
            imgs[n] = self.r.render().copy()
        return self._measure(d, imgs)

    def _measure(self, d, imgs):
        det = {n: self.find_ball(imgs[n]) for n in imgs}
        out = {"imgs": imgs, "det": det, "pos": None, "ray": None}
        dl, dr = det["left_eye"], det["right_eye"]
        if dl is None and dr is None:
            return out
        c = self.cam["left_eye"]
        R = d.cam_xmat[c].reshape(3, 3)
        u, v = (0.5 * (dl[0] + dr[0]), 0.5 * (dl[1] + dr[1])) if (dl is not None and dr is not None) else (dl or dr)[:2]
        ray = R @ np.array([(u - self.cx) / self.f, -(v - self.cy) / self.f, -1.0])
        out["ray"] = ray / np.linalg.norm(ray)
        gs = []
        for n, dt in (("left_eye", dl), ("right_eye", dr)):
            if dt is None:
                continue
            cn = self.cam[n]
            Rn = d.cam_xmat[cn].reshape(3, 3)
            rn = Rn @ np.array([(dt[0] - self.cx) / self.f, -(dt[1] - self.cy) / self.f, -1.0])
            if rn[2] < -1e-3:
                lam = (self.ball_r - d.cam_xpos[cn][2]) / rn[2]
                gs.append(d.cam_xpos[cn] + lam * rn)
        if gs:
            out["pos_ground"] = np.mean(gs, axis=0)
        # 視差（ステレオ）の 3 次元の位置（vz.Eyes.look と同じ）。11/05 まで入れ忘れていて、受け手はいつも「向き＋床」で測っていた
        if dl is not None and dr is not None:
            disp = dl[0] - dr[0]
            if disp >= 0.5:
                Z = self.f * vz.EYE_BASELINE / disp
                p_cam = np.array([(dl[0] - self.cx) * Z / self.f, -(0.5 * (dl[1] + dr[1]) - self.cy) * Z / self.f, -Z])
                out["pos"] = d.cam_xpos[c] + R @ p_cam
        return vz.drop_partial(out, d.cam_xpos[c], self.f, self.ball_r)


def neck_ik(d, m, p, prefix=""):
    """vz.neck_ik の、前置きつき。"""
    tb = m.body(prefix + "Trunk").id
    h1, h2 = m.body(prefix + "H1").id, m.body(prefix + vz.HEAD).id
    q = d.xmat[tb].reshape(3, 3).T @ (p - d.xpos[tb]) - m.body_pos[h1]
    psi = np.arctan2(q[1], q[0])
    r = np.hypot(q[0], q[1])
    qz = q[2] - m.body_pos[h2][2]
    rho = np.hypot(r, qz)
    theta = np.arcsin(np.clip(vz.EYE_POS[2] / rho, -1, 1)) - np.arctan2(qz, r)
    return psi, theta


def place_robot(m, d, ctl, xy, yaw):
    """ロボットを立つ姿勢で (x, y)・向き yaw に置き、関節の目標も立つ姿勢にする。"""
    q = t1.home_qpos()
    r = ctl.root_q
    d.qpos[r:r + 7] = [xy[0], xy[1], q[2], np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    n_j = len(q) - 7
    d.qpos[r + 7:r + 7 + n_j] = q[7:]
    for a in range(m.nu):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        if (name.startswith(B)) == (ctl.prefix == B):
            d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a][0]]]


class Agent:
    """1 台分の頭脳：目でボールを測り、蹴る 1 歩を計画し、方策で走って蹴る。中身は play.run と同じ（P0）。
    role="pass"：止まったボールを、aim_fn(t) の所を狙って蹴る（胴の向き＝蹴る向き）。
    role="shoot"：転がってくるボールを、ゴールへ蹴る。ボールが転がり始めた時刻は start_roll(t) で受け取る"""

    def __init__(self, m, d, policy, cfg, side, prefix, role, goal, aim_fn=None, phase0=0.0):
        self.m, self.d, self.cfg, self.side, self.prefix, self.role, self.goal, self.aim_fn = m, d, cfg, side, prefix, role, goal, aim_fn
        self.ctl = PrefixKickController(m, policy, cfg, prefix)
        self.ctl.phase = phase0
        self.bq, self.bv = self.ctl.bq, self.ctl.bv
        self.a_yaw, self.a_pitch = m.actuator(prefix + "AAHead_yaw").id, m.actuator(prefix + "Head_pitch").id
        self.neck = np.array([0.0, 0.3])
        self.eyes, self.kf, self.rp = PrefixEyes(m, prefix), vz.BallFilter(), vz.RollPredictor()
        self.kick_foot = prefix + t1.FEET[side]
        self.lat_sign = 1.0 if side == 0 else -1.0
        self.x_off = PASS_X_OFF if role == "pass" else P.X_OFF   # 蹴る 1 歩の真ん中で、ボールの中心を胴のこれだけ前に（出し手は別。11/05）
        self.lim_vy, self.lim_wz = float(cfg.kick_vy[1]), float(cfg.kick_wz[1])
        self.lat_commit = P.LAT_COMMIT if self.lim_vy <= 0.1 + 1e-6 else P.LAT_COMMIT_WIDE
        self.static = role == "pass"
        self.t_roll = 0.0 if self.static else None          # 受け手：パスが出た時刻（それまでは道筋を測らない）
        self.far_v = None                                    # 受け手が見定めたパスの速さ（RECV_FAR_V）
        self.stand = PASS_STAND and role == "pass"           # 止まって蹴る出し手
        self.mode = "run" if self.stand else "wait"
        self.ball_known = None                               # 止まって蹴る出し手：目に入らない時のボールの置き場所
        self.pending, self.seen, self.last_seen = [], None, -1.0
        self.st = None
        self.k_start = self.k_end = None
        self.cmd_fixed = None
        self.log = dict(role=role, side="left" if side == 0 else "right")
        self.touch, self.touch_t, self.first_body, self.fell = {}, None, None, False
        self.hist = []
        self.dbl_total, self.dbl_cur, self.dbl_max, self.dbl_n = 0.0, 0.0, 0.0, 0
        self.post_tilt = self.post_yaw = 0.0
        self.t_after = None
        self.on = np.array([True, True])
        self.tr = []
        self.yaw0 = 0.0                                      # 待つ間に保つ向き（出し手はパスの向き）
        self.look_hint = None                                # ボールを見失った時に見る所（味方が伝える）。関数で、(x, y) か None を返す
        self.vt = 0.0                                        # 蹴った直後のボールの速さの目標（速さの目標を観測に持つ方策＝パス。P1）
        self.ball_v_check = 0.3                              # 判定：受け手が蹴る時、ボールがこれ以上の速さで転がっている（スルーパスは 1.0。11/04）
        self.prefer_lat = False                              # 蹴る 1 歩は、ボールが蹴る足の線に最も近い 1 歩（スルーパス）
        self.slow_ok = False                                 # 止まりかけのボールも蹴る 1 歩に選ぶ（スルーパス。P2-B）
        self.head_bias = PASS_HEAD_BIAS                      # 出し手の胴の向きのずれの差し引き（°）
        self.bias_vt = role == "pass"                        # 差し引きを蹴る速さの目標で変える（PASS_HEAD_BIAS_VT。スルーパスの場面は使わない）
        self.lead = RECV_LEAD if role == "shoot" else P.LEAD   # 蹴る 1 歩を決めるのは、その 1 歩が始まるこれだけ前（受け手は RECV_LEAD。11/06）
        self.rot_k = PASS_ROT_K if role == "pass" else 0.0   # ＞0 なら、差し引きをボールの横の位置から見込む（11/06）
        self.lat_tgt = PASS_LAT_TGT if role == "pass" else t1.FOOT_Y   # 胴を寄せる時の、蹴る足の外側へのボールの横の狙い
        if self.stand:
            self.lat_tgt = PASS_LAT_TGT + PASS_STAND_OUT
        self.bkf = vz.KickedBallKF() if role == "shoot" else None   # 受け手：蹴ったボールの物理を入れたカルマンフィルタ（11/04）
        self.planned = None                                  # 味方が伝えたボールの道筋の予定（出し手が受け手に合わせる。P2）
        self.on_plan = None                                  # 出し手：予定を決める前に、毎回の 1 歩の候補を知らせる（狙う所を決める）
        self.on_commit = None                                # 出し手：予定を決めた時に知らせる（パスの強さを決め、受け手へ伝える）
        self.ctl.kobs = self._ko(np.zeros(9))

    def _ko(self, ko):
        """蹴る観測（9）に、方策が持つなら速さの目標を足す（予定がある時だけ）。"""
        if self.cfg.get("kick_vt_obs", False):
            return np.hstack([ko, self.vt * ko[0]])
        return ko

    def planned_at(self, tt_abs):
        """味方が伝えた道筋で、時刻 tt_abs のボールの位置と速さ。"""
        pp = self.planned
        tau = tt_abs - pp["t0"]
        if tau <= 0:
            return pp["K"].copy(), np.zeros(2)
        x_, v_ = kicked_ball(pp["v0"], tau)
        return pp["K"] + pp["u"] * x_, pp["u"] * v_

    # ---- 状態 ----
    def yaw(self):
        return self.ctl.yaw(self.d)

    def pos(self):
        return self.d.xpos[self.ctl.trunk, :2].copy()

    def vel_w(self):
        return self.d.qvel[self.ctl.root_v:self.ctl.root_v + 2].copy()

    def start_roll(self, t):
        """受け手：パスが出た（ボールが転がり始めた）。道筋の測り直しを始める。"""
        if self.t_roll is None:
            self.t_roll = t
            self.rp = vz.RollPredictor()

    def window(self, b):
        """胴の向き（＝蹴る向き）の範囲。受け手はゴールへ、出し手は狙う所へ。"""
        if self.role == "shoot":
            return P.goal_window(self.goal, b)
        tgt = self.aim_fn(self.d.time)
        dv = tgt - b
        c = float(np.arctan2(dv[1], dv[0]))
        # 胴が狙いより前へ向きがちなので、受け手の側へ戻す（右足のパス＝右へ回して蹴る向きなら −、左足なら ＋）
        bias = self.head_bias
        if self.role == "pass" and self.bias_vt and self.vt > 0.0:   # 蹴る速さの目標で変える
            bias += PASS_HEAD_BIAS_VT * (self.vt - PASS_HEAD_VT0)
            if self.vt < PASS_WEAK_VT:
                bias = PASS_WEAK_BIAS + PASS_WEAK_BIAS_VT * (self.vt - PASS_HEAD_VT0)
        if self.rot_k > 0.0:                                 # 蹴る足の外側へのボールのずれ（胴から見て）から、蹴る 1 歩で回る量を見込む
            rel_ = rot(-self.yaw(), b - self.pos())
            off = float(rel_[1]) * self.lat_sign if rel_[0] < 1.0 else (PASS_ROT_B - self.head_bias) / self.rot_k   # 遠い間はいつもの差し引き
            bias = float(np.clip(PASS_ROT_B - self.rot_k * off, 0.0, 2.0 * self.head_bias))
        c -= np.radians(bias) * (1.0 if self.side == 1 else -1.0)
        tol = float(np.arctan(PASS_TOL / max(np.linalg.norm(dv), 1.0)))
        return c - tol, c + tol

    # ---- 制御の 1 回（play.run のループの前半と同じ） ----
    def control(self, step):
        m, d, ctl, log, side = self.m, self.d, self.ctl, self.log, self.side
        t = d.time
        bq, bv = self.bq, self.bv
        if step % P.EYE_EVERY == 0:
            self.seen = self.eyes.look(d)
            if OBS_TRACE:
                self.seen["_true"] = d.qpos[bq:bq + 3].copy()             # 調べるためだけ：撮った時の本当のボールの位置
            self.pending.append((t, self.seen))
            if len(self.pending) > 1:
                t_use, use = self.pending.pop(0)
                z = use.get("pos_ground", use["pos"])
                if z is not None:
                    self.kf.update(t_use, z, 0.5 * float(np.linalg.norm(z - d.cam_xpos[self.eyes.cam["left_eye"]])))
                    if self.t_roll is not None and t_use >= self.t_roll:
                        self.rp.add(t_use, z)
                        if self.bkf is not None and KF_RECV:
                            # 観測：ボールが浮いている（視差で測った高さが転がる時より 4 cm 以上高い）か近い（5 m 以内）時は、視差（ステレオ）の
                            # 3 次元の位置を使う。床の上にあると見なす「向き＋床」は、浮いたボールの位置を大きく間違える（pass5 のパスは
                            # 中心が 0.24〜0.39 m まで浮き、カルマンフィルタの見定めが壊れた。11/05）。遠くて床の上なら「向き＋床」の方が正確
                            zs = use.get("pos")
                            eye_p = d.cam_xpos[self.eyes.cam["left_eye"]]
                            ds = float(np.linalg.norm(zs - eye_p)) if zs is not None else 1e9
                            kind_, z_ = None, None
                            # （11/05：近い時もステレオにしていたが、床の上を転がるボールは「向き＋床」の方が正確だった（4 m 以内で誤差 中央 0.5 cm）
                            # ので、浮いている時だけにした）
                            if zs is not None and zs[2] > t1.BALL_R + 0.04:
                                self.bkf.update(t_use, zs, 0.01 + 0.0009 * ds ** 2)
                                kind_, z_ = "stereo", zs
                            elif use.get("pos_ground") is not None:
                                zg = use["pos_ground"]
                                self.bkf.update(t_use, zg, 0.005 + 0.004 * (480 / vz.EYE_H) * float(np.linalg.norm(zg - eye_p)) ** 2)
                                kind_, z_ = "ground", zg
                            if OBS_TRACE and kind_ is not None and "_true" in use:   # 調べるためだけ：測り間違いと、ボールの見えた大きさ
                                tb = use["_true"]
                                dist_ = float(np.linalg.norm(tb - eye_p))
                                r_exp = self.eyes.f * t1.BALL_R / dist_
                                rs_ = [dt[2] for dt in use["det"].values() if dt is not None]
                                log.setdefault("obs_trace", []).append(dict(
                                    t=round(t_use, 3), kind=kind_, dist=round(dist_, 2), err=round(float(np.linalg.norm(z_[:2] - tb[:2])), 3),
                                    vis=round(float(min(rs_) / r_exp), 2) if rs_ else None, n_eyes=len(rs_)))
                if use["ray"] is not None:
                    self.last_seen = t_use
            if not self.static and self.t_roll is not None and t > self.t_roll + 0.5:
                fit = self.rp.fit(t)
                if fit is not None and fit["speed"] > 0.15:
                    self.st = dict(fit, t=t)
        if DEBUG_ST and self.bkf is not None and self.bkf.x is not None and step % 5 == 0:   # 調べるためだけ：見定めと本当のボール
            pk, vk = self.bkf.at(t)
            log.setdefault("kf_trace", []).append([round(t, 2), np.round(pk, 2).tolist(), np.round(vk, 2).tolist(), round(float(self.bkf.x[4]), 2),
                                                   np.round(d.qpos[bq:bq + 3], 2).tolist(), np.round(d.qvel[bv:bv + 2], 2).tolist(),
                                                   None if self.seen is None or self.seen.get("pos") is None else np.round(self.seen["pos"], 2).tolist(),
                                                   np.round(d.qvel[bv + 3:bv + 6] * t1.BALL_R, 2).tolist()])
        st, kf = self.st, self.kf
        yaw = self.yaw()
        p_now = self.pos()
        v_now = float(rot(-yaw, self.vel_w())[0])
        self.v_now = v_now
        if (self.role == "shoot" and RECV_FAR_V > 0.0 and FAR_POLICY[0] is not None and self.far_v is None and self.t_roll is not None
                and t > self.t_roll + 0.25 and self.bkf is not None and self.bkf.x is not None
                and (RECV_FAR_SIG <= 0.0 or t > self.t_roll + 0.7 or np.sqrt(self.bkf.P[2, 2] + self.bkf.P[3, 3]) < RECV_FAR_SIG)):
            self.far_v = self.bkf.speed_dir()[0]             # 目とカルマンフィルタで見定めたパスの速さで、遠いパスの受け方に切り替える
            log["far_v_seen"] = round(self.far_v, 2)
            if RECV_FAR_INV and self.far_v < RECV_FAR_V:
                self.ctl.policy, self.lead = self.near_policy, RECV_LEAD
            elif not RECV_FAR_INV and self.far_v >= RECV_FAR_V:
                self.ctl.policy, self.lead = FAR_POLICY[0], RECV_FAR_LEAD

        # 蹴ったボールは初めの約 1 秒は滑っていて、目の道筋の当てはめ（一定の減速）が合わない。それまでは味方が伝えた予定の道筋を使う
        use_plan = self.planned is not None and (st is None or self.t_roll is None or t < self.t_roll + KICK_ROLL_T)

        use_kf = KF_RECV and self.bkf is not None and self.bkf.x is not None and self.t_roll is not None

        def ball_at(tt):
            if use_kf:
                return self.bkf.at(t + tt)[0]
            if use_plan:
                return self.planned_at(t + tt)[0]
            if st is not None:
                return vz.RollPredictor.at(st, tt + t - st["t"])
            return kf.x[:2].copy() if kf.x is not None else self.ball_known

        def ball_vel(tt):
            if use_kf:
                return self.bkf.at(t + tt)[1]
            if use_plan:
                return self.planned_at(t + tt)[1]
            if st is not None:
                return vz.RollPredictor.vel(st, tt + t - st["t"])
            return None

        def kobs_after(during_):
            u = np.array([np.cos(log["_yaw_touch"]), np.sin(log["_yaw_touch"])])
            b_est = log["_ball_touch_est"] + u * P.KICKED_V * (t - self.touch_t)
            return self._ko(np.hstack([1.0, side == 0, side == 1, 0.0, during_, rot(-yaw, b_est - p_now), rot(-yaw, u * P.KICKED_V)]))
        self._ball_at = ball_at

        if self.mode == "wait":
            ctl.cmd = np.array([P.V_WAIT, 0.0, float(np.clip(-2.0 * (yaw - self.yaw0), -0.5, 0.5))])
            ready = (st is not None) if not self.static else (kf.x is not None)
            if (ready and self.t_roll is not None and t > self.t_roll + P.T_STEER) or (self.planned is not None and not self.static):
                self.mode = "run"
        if self.mode == "run" and step % 10 == 0 and DEBUG_ST:      # 調べるためだけ：目で測った道筋と本当のボール
            log.setdefault("st_trace", []).append([round(t, 2), None if st is None else round(st["speed"], 2),
                                                   None if st is None else np.round(vz.RollPredictor.at(st, t - st["t"]), 2).tolist(),
                                                   np.round(d.qpos[bq:bq + 2], 2).tolist(), round(float(np.linalg.norm(d.qvel[bv:bv + 2])), 2),
                                                   None if kf.x is None else np.round(kf.x[:2], 2).tolist()])
        if self.mode == "run" and self.stand:
            # 止まって蹴る：ボールの後ろで足踏みして待ち、狙う所へ向く。蹴る時刻は場面の見込み（ADAPT_T_KICK）に近い 1 歩
            b_aim = ball_at(0.0)
            rel = rot(-yaw, b_aim - p_now)
            weak_ = self.vt < PASS_WEAK_VT
            if PASS_WEAK_VT > 0.0:
                self.lat_tgt = PASS_LAT_TGT + (PASS_WEAK_OUT if weak_ else 0.0)
            e_lat = -rel[1] + self.lat_sign * self.lat_tgt
            plan = None
            for k in range(12):
                ph = (ctl.phase + (0.0 if side == 0 else 0.5)) % 1.0
                t_start = (((self.cfg.duty - ph) % 1.0) + k) / ctl.freq
                t_c = t + t_start + 0.48 * (1 - self.cfg.duty) / ctl.freq
                if t_start >= self.lead and t_c >= ADAPT_T_KICK - 0.25:
                    plan = (0.0, t_start, t_start + (1 - self.cfg.duty) / (2 * ctl.freq), b_aim)
                    break
            planned_ = plan is not None and self.on_plan is not None and self.on_plan(t, plan)
            lo_, hi_ = self.window(b_aim)
            wz = float(np.clip(2.0 * (0.5 * (lo_ + hi_) - yaw), -0.5, 0.5))
            vx = float(np.clip(0.8 * (rel[0] - PASS_STAND_X), 0.0, 0.2))
            vy = float(np.clip(-(PASS_STAND_K if weak_ or PASS_WEAK_VT <= 0.0 else PASS_STRONG_K) * e_lat, -PASS_STAND_VY, PASS_STAND_VY))
            ctl.cmd = np.array([vx, vy, wz])
            wait_ = (weak_ or PASS_WEAK_VT <= 0.0) and t < ADAPT_T_KICK - self.lead + PASS_STAND_WAIT
            lat_ok = abs(e_lat) < (PASS_STAND_LAT if wait_ else self.lat_commit)
            if planned_ and plan[1] <= self.lead + 1.0 / ctl.freq and lat_ok:
                self.mode = "kick"
                ctl.k = dict(side=side, start=ctl.step + int(round(plan[1] / P.CTRL_DT)),
                             end=ctl.step + int(round((plan[1] + (1 - self.cfg.duty) / ctl.freq) / P.CTRL_DT)))
                self.k_start, self.k_end = t + plan[1], t + plan[1] + (1 - self.cfg.duty) / ctl.freq
                self.cmd_fixed = np.array([vx, float(np.clip(vy, -self.lim_vy, self.lim_vy)), float(np.clip(wz, -self.lim_wz, self.lim_wz))])
                ctl.cmd = self.cmd_fixed.copy()
                log.update(commit_t=round(t, 2), v_cmd=round(vx, 2), e_lat_commit_cm=round(e_lat * 100, 1))
                if self.on_commit is not None:
                    self.on_commit(t)
        elif self.mode == "run":
            plan, v_need, cands = None, [], []
            for k in range(8):
                ph = (ctl.phase + (0.0 if side == 0 else 0.5)) % 1.0
                t_start = (((self.cfg.duty - ph) % 1.0) + k) / ctl.freq
                if t_start < self.lead:
                    continue
                t_mid = t_start + (1 - self.cfg.duty) / (2 * ctl.freq)
                if self.planned is not None and self.t_roll is None and not self.static and abs(t + t_mid - self.planned["tm"]) > 0.15:
                    continue                                 # パスの前は、出し手が合わせた 1 歩に向けて走るだけ（P2）
                b = ball_at(t_mid)
                rel_k = rot(-yaw, b - p_now)
                D = float(rel_k[0])
                vb_ = ball_vel(t_mid)
                vb_mid = float(np.linalg.norm(vb_)) if vb_ is not None and (st is not None or self.planned is not None) else None
                rolling = vb_mid is None or vb_mid >= P.BALL_V_MIN or self.slow_ok
                if self.slow_ok and vb_mid is not None and vb_mid > THRU_V_MAX:
                    continue                                 # スルーパス：通り道を速く横切る時ではなく、止まりかけた所で蹴る
                v = (D - self.x_off) / t_mid / P.SPEED_GAIN
                if rolling:
                    v_need.append(v)
                lat_over = abs(-rel_k[1] + self.lat_sign * self.lat_tgt) - P.LAT_RATE * t_mid - self.lat_commit
                if P.V_RANGE[0] <= v <= P.V_RANGE[1] and rolling:
                    cands.append((lat_over, (v, t_start, t_mid, b), abs(-rel_k[1] + self.lat_sign * self.lat_tgt)))
                    if (not P.PLAN_LAT or lat_over <= 0.0) and not self.prefer_lat:
                        break
            if cands and self.prefer_lat:                    # スルーパス：ボールが蹴る足の線を横切る 1 歩（浅い角度で来るので、最初に届く 1 歩では早すぎた）
                plan = min(cands, key=lambda c: c[2])[1]
            elif cands:
                plan = cands[-1][1] if (not P.PLAN_LAT or cands[-1][0] <= 0.0) else min(cands, key=lambda c: c[0])[1]
            if self.on_plan is not None and plan is not None:
                self.on_plan(t, plan)
            thru_wait = plan is None and self.slow_ok and self.planned is not None and "tm" in self.planned
            if thru_wait:                                    # スルーパス：蹴る 1 歩が決まるまでは、ボールの止まる所へ、伝えられた時刻に着く速さで
                b_aim = self.planned_at(t + 30.0)[0]          # （転がっているボールへ寄ると、追い越していくボールに当たった）
            else:
                b_aim = plan[3] if plan is not None else ball_at(1.5)
            rel = rot(-yaw, b_aim - p_now)
            e_lat = -rel[1] + self.lat_sign * self.lat_tgt
            vy = float(np.clip(-P.K_LAT * e_lat, -P.VY_MAX, P.VY_MAX))
            head = yaw - np.arctan(P.K_HEAD * e_lat / max(rel[0] - self.x_off, 0.8))
            lo_, hi_ = self.window(b_aim)
            if self.role == "shoot" and RECV_RUN_WIN > 0.0 and self.t_roll is not None:   # 蹴る 1 歩が遠い間は、斜めに走って寄ってよい
                t_k_ = plan[2] if plan is not None else RECV_RUN_T1
                wide_ = np.radians(RECV_RUN_WIN) * float(np.clip((t_k_ - RECV_RUN_T0) / (RECV_RUN_T1 - RECV_RUN_T0), 0.0, 1.0))
                lo_, hi_ = lo_ - wide_, hi_ + wide_
            head = float(np.clip(head, lo_, hi_))
            wz = float(np.clip(2.0 * (head - yaw), -0.5, 0.5))
            if plan is not None:
                vx = plan[0]
            elif thru_wait:
                t_left = max(self.planned["tm"] - t, 0.5)
                vx = float(np.clip((rel[0] - self.x_off) / t_left / P.SPEED_GAIN, *P.V_RANGE))
            elif v_need and max(v_need) < P.V_RANGE[0]:
                vx = P.V_SLOW
            else:
                vx = P.V_RANGE[1]
            if RECV_INTERCEPT and self.role == "shoot" and plan is not None and self.t_roll is not None:
                yaw_g_ = 0.5 * sum(P.goal_window(self.goal, plan[3]))    # 蹴る時の胴の向き（ゴールの真ん中）
                p_t_ = plan[3] - rot(yaw_g_, np.array([self.x_off, self.lat_sign * self.lat_tgt]))   # その時に胴がいるべき所
                v_w_ = (p_t_ - p_now) / max(plan[2], 0.3)                # 追いつくのに要る速さ（床の上の向きと大きさ）
                head = float(np.clip(np.arctan2(v_w_[1], v_w_[0]), lo_, hi_))
                wz = float(np.clip(2.0 * (head - yaw), -0.5, 0.5))
                v_b_ = rot(-yaw, v_w_) / P.SPEED_GAIN
                vx = float(np.clip(v_b_[0], *P.V_RANGE))
                vy = float(np.clip(v_b_[1], -P.VY_MAX, P.VY_MAX))
            vx = min(vx, max(v_now, 0.3) + 0.5)
            ctl.cmd = np.array([vx, vy, wz])
            if self.touch_t is None:
                if plan is None:
                    why = "none" if not v_need else ("close" if max(v_need) < P.V_RANGE[0] else "far")
                elif plan[1] > self.lead + 1.0 / ctl.freq:
                    why = "lead"
                else:
                    bad_v, bad_l = abs(plan[0] * P.SPEED_GAIN - v_now) >= (RECV_DV if self.role == "shoot" else 0.35), abs(e_lat) >= self.lat_commit
                    why = "dv_lat" if bad_v and bad_l else ("dv" if bad_v else ("lat" if bad_l else "ok"))
                w_ = log.setdefault("wait_why", {})
                w_[why] = w_.get(why, 0) + 1
            # 蹴る 1 歩を決めるのは、パスが出て目で本当の道筋を測ってから（伝えられた予定のまま決めると、パスの強さのばらつき
            # σ 0.34 m/s で着く時刻が約 0.5 秒ずれ、合わせ直せなかった。P2）
            time_ok = self.t_roll is not None and t > self.t_roll + (PLAN_COMMIT_T if self.planned is not None else P.T_COMMIT)
            if RECV_FAR_SIG > 0.0 and self.role == "shoot" and self.far_v is None:
                time_ok = False                              # 遠いか近いかを見定めるまで、蹴る 1 歩を決めない
            if (plan is not None and time_ok and plan[1] <= self.lead + 1.0 / ctl.freq
                    and abs(plan[0] * P.SPEED_GAIN - v_now) < (RECV_DV if self.role == "shoot" else 0.35) and abs(e_lat) < self.lat_commit):
                self.mode = "kick"
                ctl.k = dict(side=side, start=ctl.step + int(round(plan[1] / P.CTRL_DT)),
                             end=ctl.step + int(round((plan[1] + (1 - self.cfg.duty) / ctl.freq) / P.CTRL_DT)))
                self.k_start, self.k_end = t + plan[1], t + plan[1] + (1 - self.cfg.duty) / ctl.freq
                self.cmd_fixed = np.array([plan[0], float(np.clip(vy, -self.lim_vy, self.lim_vy)), float(np.clip(wz, -self.lim_wz, self.lim_wz))])
                ctl.cmd = self.cmd_fixed.copy()
                log.update(commit_t=round(t, 2), v_cmd=round(plan[0], 2), e_lat_commit_cm=round(e_lat * 100, 1))
                if self.bkf is not None and self.bkf.x is not None:   # 記録：蹴る 1 歩を決めた時のボールの見定め（後で本当の道筋と比べる）
                    self.kf_commit = copy.deepcopy(self.bkf)
                if self.on_commit is not None:
                    self.on_commit(t)
        if self.mode == "kick":
            k_start, k_end = self.k_start, self.k_end
            t_to = k_start - t
            t_mid_rem = (k_start + k_end) / 2 - t
            during = k_start <= t <= k_end
            b_mid = ball_at(max(t_mid_rem, 0.0))
            rel = rot(-yaw, b_mid - p_now)
            if t < k_start - P.STEER_STOP:
                e_lat = -rel[1] + self.lat_sign * self.lat_tgt
                head = yaw - np.arctan(P.K_HEAD * e_lat / max(rel[0], 0.5))
                head = float(np.clip(head, *self.window(b_mid)))
                vx_ = self.cmd_fixed[0]
                if RECV_KF_VX > 0.0 and self.role == "shoot" and self.touch_t is None:
                    v_need_ = (rel[0] - self.x_off) / max(t_mid_rem, 0.2) / P.SPEED_GAIN
                    vx_ = float(np.clip(np.clip(v_need_, vx_ - RECV_KF_VX, vx_ + RECV_KF_VX), *P.V_RANGE))
                    log["kf_vx_end"] = round(vx_, 2)
                ctl.cmd = np.array([vx_, float(np.clip(-P.K_LAT * e_lat, -self.lim_vy, self.lim_vy)),
                                    float(np.clip(2.0 * (head - yaw), -self.lim_wz, self.lim_wz))])
            moving_ = st is not None or (self.planned is not None and not self.static)
            show = t_mid_rem <= P.SHOW_MOVING if moving_ else t_to <= P.SHOW_STATIC
            bv_ = ball_vel(0.0)
            bvel = rot(-yaw, bv_) if bv_ is not None else np.zeros(2)
            ctl.kobs = self._ko(np.hstack([1.0, side == 0, side == 1, np.clip(t_to, 0.0, 1.5), during,
                                           rel if show else np.zeros(2), bvel if show else np.zeros(2)]))
            if self.touch_t is not None and P.KICKED_V > 0.0 and "_ball_touch_est" in log:
                ctl.kobs = kobs_after(during)
            if self.touch_t is not None:
                ctl.cmd = np.array([self.cmd_fixed[0], 0.0, float(np.clip(-2.0 * (yaw - log.get("_yaw_touch", yaw)), -P.WZ_AFTER, P.WZ_AFTER))])
            if t >= ((self.touch_t + 0.3) if self.touch_t is not None else k_end + 0.6):
                self.mode, self.t_after = "after", t
                ctl.kobs = self._ko(np.zeros(9))
                ctl.k = None
        if self.mode == "after":
            y0 = log.get("_yaw_touch", yaw)
            if self.role == "pass" and self.touch_t is not None and t - self.touch_t > TURN_BACK_T:
                y0 = 0.0                                     # パスの後、蹴った後の 2 秒を過ぎたらゴールの向きへ戻る
            v_after = P.V_AFTER_GOAL if self.role == "shoot" and P.V_AFTER_GOAL > 0 else (V_AFTER_PASS if self.role == "pass" else self.cmd_fixed[0])
            if self.stand:
                v_after = 0.0
            ctl.cmd = np.array([v_after, 0.0, float(np.clip(-2.0 * (yaw - y0), -P.WZ_AFTER, P.WZ_AFTER))])
            ctl.kobs = self._ko(np.zeros(9))
        # 首：ボールを見る。見失ったら、味方が伝えたボールの所（look_hint）を見る。それもなければ探す
        hint = self.look_hint() if self.look_hint is not None else None
        if t - self.last_seen > 0.8 and hint is not None:
            need = np.array(neck_ik(d, m, np.array([hint[0], hint[1], t1.BALL_R]), self.prefix))
            neck_goal = np.array([np.clip(need[0], *vz.NECK_YAW_RANGE), np.clip(need[1], *vz.NECK_PITCH_RANGE)])
        elif t - self.last_seen > 0.8:
            s_ = t - self.last_seen - 0.8
            neck_goal = np.array([1.2 * np.sin(3.0 * s_), 0.6 - 0.3 * np.cos(1.2 * s_)])
        elif kf.x is not None:
            need = np.array(neck_ik(d, m, kf.ahead(t + 0.08), self.prefix))
            neck_goal = np.array([np.clip(need[0], *vz.NECK_YAW_RANGE), np.clip(need[1], *vz.NECK_PITCH_RANGE)])
        else:
            neck_goal = self.neck
        self.neck = self.neck + np.clip(neck_goal - self.neck, -6.0 * P.CTRL_DT, 6.0 * P.CTRL_DT)
        ctl.act_step(d)
        d.ctrl[self.a_yaw], d.ctrl[self.a_pitch] = self.neck

    # ---- 物理の 1 回ごと ----
    def substep(self, bv_prev, run_start, can_touch):
        m, d, log = self.m, self.d, self.log
        self.on = pl.foot_load(m, d, self.ctl.feet) > 1.0
        if d.time > run_start + 1.0 and (self.touch_t is None or d.time < self.touch_t + 2.0):
            self.dbl_n += 1
            if self.on.all():
                self.dbl_cur += m.opt.timestep
                self.dbl_total += m.opt.timestep
                self.dbl_max = max(self.dbl_max, self.dbl_cur)
            else:
                self.dbl_cur = 0.0
        bodies = {b for b in P.ball_contacts(m, d, m.geom("ball_geom").id) if b.startswith(B) == (self.prefix == B)}
        if self.first_body is None:
            if bodies and can_touch:
                self.first_body = self.kick_foot if self.kick_foot in bodies else sorted(bodies)[0]
                self.touch_t = d.time
                log["_yaw_touch"] = self.yaw()
                if self.st is not None or self.kf.x is not None:
                    log["_ball_touch_est"] = self._ball_at(0.0)
                self.touch = dict(yaw=self.yaw(), pos=d.qpos[self.bq:self.bq + 2].copy(), ball_speed_before=float(np.linalg.norm(bv_prev)),
                                  others=sorted(bodies - {self.kick_foot}))
        elif d.time - self.touch_t < 0.3:
            self.touch["others"] = sorted(set(self.touch["others"]) | (bodies - {self.kick_foot}))

    # ---- 制御の 1 回の後 ----
    def after_step(self):
        d = self.d
        t = d.time
        yaw = self.yaw()
        self.hist.append((t, float(rot(-yaw, self.vel_w())[0])))
        self.tr.append(self.pos())
        if d.qpos[self.ctl.root_q + 2] < 0.45:
            self.fell = True
        if self.touch_t is not None and t - self.touch_t <= 2.0:
            R = d.xmat[self.ctl.trunk].reshape(3, 3)
            self.post_tilt = max(self.post_tilt, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
            self.post_yaw = max(self.post_yaw, abs(float(np.degrees((yaw - self.touch["yaw"] + np.pi) % (2 * np.pi) - np.pi))))

    def result(self):
        log = {k: v for k, v in self.log.items() if not k.startswith("_")}
        r = dict(log, fell=self.fell, touched=self.first_body, mode=self.mode)
        if self.touch_t is None:
            r.update(checks=dict(foot=False, running=False, stable=not self.fell, no_double=True))
            return r
        pre = [v for tt, v in self.hist if self.touch_t - 1.0 <= tt <= self.touch_t] or [0.0]
        dr_ = self.dbl_total / max(self.dbl_n * self.m.opt.timestep, 1e-6)
        r.update(touch_t=round(float(self.touch_t), 2), pre_v_min=round(float(min(pre)), 2),
                 ball_speed_before=round(self.touch["ball_speed_before"], 2), others=self.touch["others"],
                 post_tilt_deg=round(self.post_tilt, 1), post_yaw_deg=round(self.post_yaw, 1),
                 double_ratio=round(dr_, 4), double_max_s=round(self.dbl_max, 3), touch_pos=np.round(self.touch["pos"], 2).tolist(),
                 touch_yaw_deg=round(float(np.degrees(self.touch["yaw"])), 1))
        r["checks"] = dict(foot=self.first_body == self.kick_foot and not self.touch["others"],
                           running=self.stand or (min(pre) >= 0.8 and (self.role == "pass" or self.touch["ball_speed_before"] >= self.ball_v_check)),
                           stable=not self.fell and self.post_tilt <= 15.0 and self.post_yaw <= 15.0,
                           no_double=self.dbl_max <= 0.04 and dr_ <= 0.01)
        return r


def scenario(rng):
    """ランダムな場面（左右反転の前は、出し手が左・受け手が右）。
    受け手は (xr, −s/2) から +x を向いて走り出す。出し手は (0, +s/2) から、受け手の走る先（見込み）を向いて立ち、
    その向きの bd 先にボールが止まっている（ボールへ走って、そのまま胴の正面へ蹴ればパスになる）。"""
    s = rng.uniform(4.0, 6.0)                             # 2 台の横の間
    xr = rng.uniform(1.0, 3.0)                            # 受け手は出し手より前から
    lead = rng.uniform(4.0, 6.0)                          # 受け手がパスを受けるまでに走る距離の見込み
    bd = rng.uniform(2.5, 3.5)                            # 出し手からボールまで
    gx = rng.uniform(13.0, 17.0)                          # ゴールライン
    p0, t0 = np.array([0.0, s / 2]), np.array([xr + lead, -s / 2])
    u = (t0 - p0) / np.linalg.norm(t0 - p0)
    ball = p0 + bd * u
    return dict(p0=tuple(p0), p_yaw=float(np.arctan2(u[1], u[0])), r0=(xr, -s / 2), ball=tuple(ball), goal=dict(x=gx, y=0.0), sep=s,
                pass_dist_est=round(float(np.linalg.norm(t0 - ball)), 2))


def scenario_ideal(rng):
    """理想的な横パスの試し：2 台は横に pass_dist 離れて、並んで +x へ走る。t_pass に、受け手の走る先へ、ゴールの向きから ang の向き
    （90° は真横）から、受け手の通り道で v_end になる速さでボールを転がす（出し手は蹴らない）。"""
    dist = rng.uniform(4.0, 8.0)
    return dict(ideal=True, p0=(0.0, dist / 2), r0=(0.0, -dist / 2), p_yaw=0.0, ball=(0.0, 100.0), goal=dict(x=rng.uniform(12.0, 16.0), y=0.0),
                pass_dist=dist, v_end=rng.uniform(0.3, 2.0), t_pass=rng.uniform(1.0, 2.0), ang=90.0)


def scenario_real(rng):
    """本物のパス（P2、左右反転の前）：受け手は原点から +x へ自分のペースで走る。出し手は、受け手の通り道から D + bd 横（+y）・xK 前から、
    受け手の通り道の方（−y）を向いて走り出し、bd 先のボール K = (xK, D) を、受け手の蹴る 1 歩に合わせて蹴る（パスは約 D m）。"""
    D = rng.uniform(5.0, 6.0)                             # 約 4 m/s のパスが 2〜3 秒で届く距離（蹴ったボールは約 6.3 m で止まる）
    bd = rng.uniform(5.5, 6.5)                            # 出し手の助走（4〜5 m では、予定を決める前にボールに当たることがあった）
    xK = rng.uniform(8.0, 9.5)                            # 受け手が約 6 秒で来る所（約 4 m/s のパスは約 2.2 秒で届く）
    return dict(real=True, p0=(xK, D + bd), p_yaw=-np.pi / 2, r0=(0.0, 0.0), ball=(xK, D),
                goal=dict(x=xK + rng.uniform(5.0, 9.0), y=0.0), pass_dist=D)


def scenario_thru(rng):
    """スルーパス（P2-B、左右反転の前）：受け手は原点から +x へ自分のペースで走る。出し手は受け手の D 横（+y）・少し前から、
    見込みのパスの向きの線の後ろから走り込み、ボール K を受け手の前の空いた所 M へ斜め前に約 6 m/s で蹴る。ボールは約 3.5 秒・
    約 12 m 転がり、約 1.5 m/s（1.0 m/s 以上と決めた。11/04）で受け手の蹴る足の前を通る。"""
    D = rng.uniform(6.0, 7.0)
    xK = rng.uniform(0.0, 2.0)
    bd = rng.uniform(5.5, 6.5)                            # 出し手の助走（2.5〜3.5 m では、予定を決める前にボールに当たった）
    a = -np.arctan2(D, 10.0)                              # 見込みのパスの向き（受け手の通り道の約 10 m 先へ、斜め前に約 33°）
    # （ゴールの向きへ走り込むと、胴をパスの向きへ回した時にボールが蹴る足の線から外れ、合わせられなかった）
    return dict(real=True, thru=True, p0=(xK - bd * np.cos(a), D - bd * np.sin(a)), p_yaw=float(a), r0=(0.0, 0.0), ball=(xK, D),
                goal=dict(x=xK + 10.0 + rng.uniform(5.0, 9.0), y=0.0), pass_dist=12.0)


def adapt_v_end(D):
    """道のり D のパスが、受け手の蹴る 1 歩で持つべき速さの範囲。"""
    return (ADAPT_NEAR_V_LO if D < ADAPT_NEAR_D else PASS_V_END_ALL[0], PASS_V_END_ALL[1])


# 場面の中で出し手が計画する時だけの、着く速さの下限（5 m 以上のパス）と狙い（場面を作る時は adapt_v_end のまま）。
# 中くらいのパスは、計画の着く速さが 1.1〜1.2 m/s と 1.0 の境目すれすれで、受け手が少し遅れると 1.0 を割った（11/06）
PLAN_V_END_LO = float(__import__("os").environ.get("PLAN_V_END_LO", PASS_V_END_ALL[0]))
PLAN_V_END_AIM = float(__import__("os").environ.get("PLAN_V_END_AIM", PASS_V_END_AIM))


def adapt_v_end_plan(D):
    lo, hi = adapt_v_end(D)
    return (max(lo, PLAN_V_END_LO) if D >= ADAPT_NEAR_D else lo, hi)


def adapt_plan(K, t_k=ADAPT_T_KICK, side=-1.0):
    """場面を作る時の見込み：受け手（原点から +x、x ≒ 1.7 t − 2.5）の蹴る足の前へ、時刻 t_k に K から蹴ったボールが
    約 1.5 m/s で着く所 M と、その時の蹴り出しの速さ・道のり・パスの向き。合う所がなければ None。"""
    best = None
    for T in np.arange(ADAPT_T_MIN, 6.0, 0.05):
        M = np.array([ADAPT_R_SPEED[0] * (t_k + T) + ADAPT_R_SPEED[1] + P.X_OFF, side * t1.FOOT_Y])
        D = float(np.linalg.norm(M - K))
        lo, hi = PASS_V0_ALL
        if kicked_ball(hi, T)[0] < D or kicked_ball(lo, T)[0] > D:
            continue
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if kicked_ball(mid, T)[0] < D else (lo, mid)
        v0 = 0.5 * (lo + hi)
        v_end = kicked_ball(v0, T)[1]
        lo_, hi_ = adapt_v_end(D)
        if lo_ <= v_end <= hi_ and (best is None or abs(v_end - PASS_V_END_AIM) < abs(best["v_end"] - PASS_V_END_AIM)):
            u = (M - K) / D
            best = dict(M=M, T=float(T), D=D, v0=float(v0), v_end=float(v_end), ang=float(np.degrees(np.arctan2(abs(u[1]), u[0]))))
    return best


def scenario_adapt(rng):
    """相手に合わせるパス（11/05、左右反転の前）：受け手は原点から +x へ自分のペースで走る。ボール K は受け手の通り道から s 横・xK 前。
    出し手は、見込みの受ける所 M へのパスの向きの線の後ろから走り込み、受け手の距離に合わせた速さで蹴る（近ければ遅く、遠ければ速く前方へ）。
    見込みで、出し手が出せる速さで届かない場面、パスの向きが受け手の走る向きから 25° より浅い・95° より深い場面は選び直す。
    近い・遠いが同じくらい出るように、まず道のりの目安 D_aim を 3〜10 m から選び、見込みの道のりがその ±0.5 m の場面を探す。"""
    d_aim = rng.uniform(*ADAPT_D)
    for try_ in range(1000000):
        if try_ % 100000 == 99999:                        # この道のりの場面がない（種 3 の横から遠いパスの 9.9 m）。道のりの目安を選び直す。11/06
            d_aim = rng.uniform(*ADAPT_D)
        s = rng.uniform(*ADAPT_S)
        xK = rng.uniform(*ADAPT_XK)
        K = np.array([xK, s])
        c = adapt_plan(K)
        if c is None or not (ADAPT_ANG[0] <= c["ang"] <= ADAPT_ANG[1]) or abs(c["D"] - d_aim) > 0.5:
            continue
        bd = rng.uniform(5.5, 6.5)
        if PASS_STAND:                                    # 止まって蹴る：ボールのすぐ後ろから
            bd = PASS_STAND_X
        u = (c["M"] - K) / c["D"]
        # 出し手は蹴る足（右足。受け手が右側＝ −y にいるので）の線がボールに向かうように、胴を蹴る足と反対の側（左）へ FOOT_Y ずらして
        # 走り出す（11/05）。胴の真ん中の線から走らせると、走り込みの間ずっと横へ寄り（横の指令 0.3 m/s いっぱい）、体が前へ約 10° 回って
        # パスの向きが計画より前へずれた
        # 助走の線は、蹴る時に体が前へ回る分（PASS_HEAD_BIAS）を見込んで、受け手の側へ回しておく（11/05。右足で蹴る時、左へそれるのを
        # 見込んで蹴るのと同じ）。胴の向きだけ戻すと、蹴る足の線がボールから外れて横へ寄り続け、その間にまた体が前へ回った
        rot_ = PASS_RUNUP_ROT + PASS_HEAD_BIAS_VT * (vt_for(c["v0"]) - PASS_HEAD_VT0)   # 速く蹴るほど多く回す（PASS_HEAD_BIAS_VT）
        if vt_for(c["v0"]) < PASS_WEAK_VT:
            rot_ = PASS_WEAK_BIAS + PASS_WEAK_BIAS_VT * (vt_for(c["v0"]) - PASS_HEAD_VT0)
        a_ = np.arctan2(u[1], u[0]) - np.radians(rot_)   # 左右反転の前：受け手は −y 側、前（ゴール）は +x。受け手の側へ＝角を減らす
        ub = np.array([np.cos(a_), np.sin(a_)])
        n_left = np.array([-ub[1], ub[0]])
        p0 = K - bd * ub + n_left * PASS_LAT_TGT
        return dict(real=True, adapt=True, p0=tuple(p0), p_yaw=float(a_), r0=(0.0, 0.0), ball=(xK, s),
                    # 斜め前からのパス（11/06）では出し手が受け手より前から走り込むので、ゴールは出し手の走り出す所より 1.5 m 以上先に置く
                    goal=dict(x=max(float(max(xK, c["M"][0])) + rng.uniform(5.0, 9.0), float(p0[0]) + 1.5), y=0.0), pass_dist=round(c["D"], 2),
                    est=dict(s=round(s, 2), xK=round(xK, 2), D=round(c["D"], 2), v0=round(c["v0"], 2), ang=round(c["ang"], 1)))
    raise RuntimeError(f"道のり {d_aim:.1f} m の場面が作れない")


def mirror(scn):
    f = lambda p: (p[0], -p[1])  # noqa: E731
    return dict(scn, p0=f(scn["p0"]), r0=f(scn["r0"]), ball=f(scn["ball"]), goal=dict(scn["goal"], y=-scn["goal"]["y"]), p_yaw=-scn["p_yaw"])


def run_pass(scn, policy, cfg, video=None, label="", phase0=0.0, pass_policy=None, pass_cfg=None):
    goal = scn["goal"]
    tell_rng = np.random.default_rng(int(abs(scn["p0"][0] * 1e6 + scn["p0"][1] * 1e3)) % 2 ** 31)   # 伝える誤差（場面ごとに決まる）
    m = build_two(goal)
    ball_gid = m.geom("ball_geom").id
    d = mujoco.MjData(m)
    # 足：受け手が出し手の右（y が小さい）なら、出し手は右足・受け手は左足
    r_right = scn["r0"][1] < scn["p0"][1]
    p_side, r_side = (1, 0) if r_right else (0, 1)
    rcv = {}
    pass_info = {}

    def aim_fn(t):
        """出し手が狙う所：受け手の今の位置から、パスが着くまでに走る分だけ前（受け手の走る先）。
        本物のパス（P2）では、受け手の蹴る 1 歩に合わせて計画した所 M。"""
        if scn.get("real") and "M" in pass_plan:
            return pass_plan["M"]
        a = rcv["a"]
        kick_pt = d.qpos[bq:bq + 2]
        r_now = a.pos()
        v_r = max(float(a.vel_w()[0]), 0.5)
        tt = np.linalg.norm(r_now - kick_pt) / PASS_V_EST + 0.6       # パスの時間（＋蹴るまでの残りの目安）
        return r_now + np.array([v_r * tt, 0.0])

    ideal = scn.get("ideal", False)                       # 理想的な横パス（出し手は蹴らず、ボールを決めた速さで転がす）
    real = scn.get("real", False)                         # 本物のパス：出し手が受け手に合わせて蹴る（P2）
    thru = scn.get("thru", False)                         # スルーパス：受け手の前の空いた所へ約 6 m/s、受け手が追いつく（P2-B）
    adapt = scn.get("adapt", False)                       # 相手に合わせるパス：速さを受け手までの道のりで決める（11/05）
    pp_, pc_ = (pass_policy, pass_cfg) if (real and pass_policy is not None) else (policy, cfg)
    psr = Agent(m, d, pp_, pc_, p_side, "", "idle" if ideal else "pass", goal, aim_fn=aim_fn, phase0=phase0)
    rec = Agent(m, d, policy, cfg, r_side, B, "shoot", goal, phase0=(phase0 + 0.5) % 1.0)
    rcv["a"] = rec
    if thru:
        rec.slow_ok = THRU_STOP
        rec.ball_v_check = 1.0
        rec.prefer_lat = not THRU_STOP
        psr.head_bias = PASS_HEAD_BIAS_THRU
        psr.bias_vt = False
        psr.rot_k = 0.0
    if adapt:
        rec.ball_v_check = 1.0
        psr.vt = vt_for(scn["est"]["v0"])                # 蹴る予定を決めるまでは、場面の見込みの速さ（胴の向きの差し引きに使う）
    pass_plan = {}

    def plan_pass(t, t_contact, K):
        """出し手が受け手に合わせる（P2）：受け手が伝えた今の位置・走る速さ・足の時間割から、受け手の蹴る 1 歩の真ん中の時刻に、
        受け手の蹴る足の前（胴の X_OFF 前、蹴る足の線）へ、PASS_V_END の範囲の速さでボールが着く、パスの向きと蹴り出しの速さを選ぶ。"""
        rc = rec.ctl
        ph = (rc.phase + (0.0 if r_side == 0 else 0.5)) % 1.0
        duty = rec.cfg.duty
        vs = [v for tt, v in rec.hist[-25:]] or [P.V_WAIT * P.SPEED_GAIN]
        v_r = max(float(np.mean(vs)), 0.5)
        y_r = rec.pos()
        best = None
        for k in range(30 if (thru or adapt) else 14):
            ts = t + (((duty - ph) % 1.0) + k) / rc.freq
            tm = ts + (1 - duty) / (2 * rc.freq)
            T = tm - t_contact
            if T < (ADAPT_T_MIN_PLAN if adapt else 1.0) or ts - t < P.LEAD + 0.2:
                continue
            M = y_r + np.array([v_r * (tm - t) + P.X_OFF, rec.lat_sign * t1.FOOT_Y])
            D = float(np.linalg.norm(M - K))
            if thru and THRU_STOP:                    # スルーパス：ボールが M で止まり、受け手はその後に追いついて蹴る
                lo, hi = PASS_V0_THRU
                if kicked_ball(hi, 1e3)[0] < D or kicked_ball(lo, 1e3)[0] > D:
                    continue
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if kicked_ball(mid, 1e3)[0] < D else (lo, mid)
                v0 = 0.5 * (lo + hi)
                t_stop = KICK_T_AIR + (1 - KICK_ROLL_RATIO) * v0 / KICK_A_SLIDE + KICK_ROLL_RATIO * v0 / KICK_A_ROLL
                if T >= t_stop + THRU_WAIT and (best is None or T < best["T"]):   # 止まってから最も早く来る 1 歩
                    best = dict(M=M, v0=v0, v_end=0.0, T=T, tm=tm, k=k, D=D, v_r=v_r)
                continue
            V0R, VER = (PASS_V0_PLAN if PASS_V0_PLAN[1] > 0 else PASS_V0_ALL, adapt_v_end_plan(D)) if adapt else (PASS_V0_THRU, PASS_V_END_THRU) if thru else (PASS_V0, PASS_V_END)
            lo, hi = V0R                              # 時刻 T にちょうど D 進む蹴り出しの速さを、蹴ったボールの動きで求める
            if kicked_ball(hi, T)[0] < D or kicked_ball(lo, T)[0] > D:
                continue
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if kicked_ball(mid, T)[0] < D else (lo, mid)
            v0 = 0.5 * (lo + hi)
            v_end = kicked_ball(v0, T)[1]
            if V0R[0] <= v0 <= V0R[1] and VER[0] <= v_end <= VER[1]:
                c = dict(M=M, v0=v0, v_end=v_end, T=T, tm=tm, k=k, D=D, v_r=v_r)
                if adapt:                             # 相手に合わせる：約 1.5 m/s で着く 1 歩（速さは道のりで決まる）
                    if best is None or abs(v_end - PLAN_V_END_AIM) < abs(best["v_end"] - PLAN_V_END_AIM):
                        best = c
                elif thru:                            # スルーパス：約 6 m/s で蹴り、約 1.5 m/s で着く 1 歩を選ぶ
                    if best is None or abs(v0 - 6.0) + abs(v_end - 1.5) < abs(best["v0"] - 6.0) + abs(best["v_end"] - 1.5):
                        best = c
                elif best is None or abs(v0 - 4.0) < abs(best["v0"] - 4.0):
                    best = c
        return best

    def contact_time(t, plan_):
        """出し手のボールに当たる時刻の見込み（蹴る 1 歩の始まり ＋ 1 歩の 48 %）。"""
        return t + plan_[1] + 0.48 * (1 - psr.cfg.duty) / psr.ctl.freq

    def on_plan(t, plan_):
        if pass_plan.get("fixed"):
            return
        K = psr.kf.x[:2].copy() if psr.kf.x is not None else np.array(scn["ball"])
        c = plan_pass(t, contact_time(t, plan_), K)
        if c is not None:
            pass_plan.update(c, K=K)
            if psr.stand and PASS_WEAK_VT > 0.0:              # 弱いパスか強いパスかは、その時の計画で決める
                psr.vt = vt_for(c["v0"])
        return c is not None

    def on_commit(t):
        """出し手が蹴る予定を決めた：パスの向きと強さを決めて、受け手へ道筋の予定を伝える。"""
        K = psr.kf.x[:2].copy() if psr.kf.x is not None else np.array(scn["ball"])
        t_c = psr.k_start + 0.48 * (psr.k_end - psr.k_start)
        c = plan_pass(t, t_c, K)
        if c is None:                                     # 合う 1 歩がない：今の狙う所のまま、真ん中の強さで
            c = dict(pass_plan) if "M" in pass_plan else None
        if c is None:
            pass_info["plan"] = "なし"
            return
        pass_plan.update(c, K=K, fixed=True, t_c=t_c)
        psr.vt = vt_for(c["v0"] - PASS_VT_RUN * (psr.cmd_fixed[0] - PASS_VT_RUN0))   # 走り込みの速さの分を差し引く
        u = (c["M"] - K) / max(np.linalg.norm(c["M"] - K), 1e-6)
        rec.planned = dict(K=K, u=u, v0=c["v0"], t0=t_c, tm=c["tm"])
        d_seen = float(np.linalg.norm(rec.kf.x[:2] - rec.pos())) if rec.kf.x is not None else None   # 受け手の目で測ったボールまでの距離
        pass_info["recv_d_seen"] = None if d_seen is None else round(d_seen, 2)
        far_ = c["D"] >= RECV_FAR_D if RECV_FAR_SEEN <= 0.0 or d_seen is None else d_seen >= RECV_FAR_SEEN
        pass_info["recv_far"] = bool(far_)
        if FAR_POLICY[0] is not None and far_ and RECV_FAR_V <= 0.0:
            rec.ctl.policy, rec.lead = FAR_POLICY[0], RECV_FAR_LEAD
        if FAR_POLICY[0] is not None and RECV_FAR_V > 0.0 and RECV_FAR_INV:
            rec.near_policy, rec.ctl.policy, rec.lead = rec.ctl.policy, FAR_POLICY[0], RECV_FAR_LEAD
        if adapt:                                         # 浅い角度で来るパスは、ボールが蹴る足の線を横切る 1 歩で蹴る
            ang = float(np.degrees(np.arctan2(abs(u[1]), u[0])))
            rec.prefer_lat = ang < ADAPT_LAT_DEG
            rec.ball_v_check = 1.0 if c["D"] >= ADAPT_NEAR_D else 0.3   # 判定：遠いパスは 1.0 m/s 以上、近いパスは 0.3 m/s 以上で転がっている
            pass_info["plan_ang"] = round(ang, 1)
        pass_info.update(plan_v0=round(c["v0"], 2), plan_v_end=round(c["v_end"], 2), plan_T=round(c["T"], 2), plan_D=round(c["D"], 2),
                         plan_M=np.round(c["M"], 2).tolist(), vt_cmd=round(psr.vt, 2), plan_t=round(t, 2))

    if real:
        psr.on_plan, psr.on_commit = on_plan, on_commit
        psr.ball_known = np.array(scn["ball"], dtype=float)

    def hint():
        """受け手へ伝えるボールの所：パスの前は、出し手の目の推定（理想的なパスの試しでは、出し手の 3 m 前）。"""
        if ideal and not launched:
            return psr.pos() + np.array([3.0, 0.0])
        if not ideal and psr.touch_t is None:
            return psr.kf.x[:2].copy() if psr.kf.x is not None else psr.pos()
        return None
    rec.look_hint = hint
    bq, bv = psr.bq, psr.bv
    place_robot(m, d, psr.ctl, scn["p0"], scn["p_yaw"])
    psr.yaw0 = scn["p_yaw"]
    place_robot(m, d, rec.ctl, scn["r0"], 0.0)
    d.qpos[bq:bq + 7] = [scn["ball"][0], scn["ball"][1], t1.BALL_R, 1, 0, 0, 0] if not ideal else [0.0, 100.0, t1.BALL_R, 1, 0, 0, 0]
    launched = False
    for a in (psr, rec):
        d.ctrl[a.a_pitch] = a.neck[1]
    mujoco.mj_forward(m, d)
    n_sub = int(round(P.CTRL_DT / m.opt.timestep))
    noslip = t1.BallNoSlip(m)

    if video is not None:
        view = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 10.0, 0.0, -28.0      # 後ろから、ゴールの方を見る
        fb, fs = ImageFont.truetype(P.FONT, 30, index=0), ImageFont.truetype(P.FONT, 20, index=0)
        view_g = mujoco.Renderer(m, 360, 640)                # ゴールを真上から写すカメラ（ボールがゴールラインを越えたかを見る。11/06）
        cam_g = mujoco.MjvCamera()
        cam_g.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_g.lookat[:] = [goal["x"] + 0.4, goal.get("y", 0.0), 0.0]
        cam_g.distance, cam_g.azimuth, cam_g.elevation = 6.5, 0.0, -90.0   # 上がゴールの奥（全体の図と同じ向き）
    if CLOSE_SHOTS:
        view_c = mujoco.Renderer(m, 360, 480)
        cam_c = mujoco.MjvCamera()
        cam_c.type = mujoco.mjtCamera.mjCAMERA_FREE
        close_touch, close_goal = [], []
    ball_tr = []
    goal_res, goal_info = None, {}
    min_gap = 1e9
    step = 0
    while True:
        t = d.time
        if ideal and not launched and t >= scn["t_pass"]:
            # 受け手の走る先 M（今の位置 ＋ 今の速さ × パスの時間）へ、ゴールの向きから ang の向き（90° は真横）から転がす
            dist, v_end = scn["pass_dist"], scn["v_end"]
            v0 = float(np.sqrt(v_end ** 2 + 2 * vz.ROLL_DECEL * dist))
            T = (v0 - v_end) / vz.ROLL_DECEL
            M = rec.pos() + np.array([max(float(rec.vel_w()[0]), 0.5) * T, 0.0])
            sg = 1.0 if scn["p0"][1] > scn["r0"][1] else -1.0
            a_ = np.radians(scn["ang"])
            L = M + dist * np.array([np.cos(a_), sg * np.sin(a_)])
            u = (M - L) / dist
            d.qpos[bq:bq + 7] = [L[0], L[1], t1.BALL_R, 1, 0, 0, 0]
            d.qvel[bv:bv + 6] = [u[0] * v0, u[1] * v0, 0.0, -u[1] * v0 / t1.BALL_R, u[0] * v0 / t1.BALL_R, 0.0]
            launched = True
            rec.start_roll(t)
            pass_info = dict(pass_speed=round(v0, 2), pass_T=round(T, 2), pass_from=np.round(L, 2).tolist(), pass_to=np.round(M, 2).tolist())
        psr.control(step)
        rec.control(step)
        if KICK_TRACE and psr.mode == "kick" and psr.k_start is not None and t <= psr.k_end + 0.3:   # 調べるためだけ：出し手の蹴る 1 歩の前後
            y_ = psr.yaw()
            pass_info.setdefault("kick_trace", []).append(dict(
                t=round(t, 2), step_rel=int(round((t - psr.k_start) / P.CTRL_DT)), ko=np.round(psr.ctl.kobs, 3).tolist(),
                v_trunk=round(float(rot(-y_, psr.vel_w())[0]), 3), ball_true=np.round(rot(-y_, d.qpos[bq:bq + 2] - psr.pos()), 3).tolist(),
                ball_v=round(float(np.linalg.norm(d.qvel[bv:bv + 2])), 3), touched=psr.touch_t is not None,
                cmd=np.round(psr.ctl.cmd, 3).tolist(), wz=round(float(d.qvel[psr.ctl.root_v + 5]), 3),
                yaw=round(float(np.degrees(y_)), 2), win=np.round(np.degrees(psr.window(d.qpos[bq:bq + 2])), 2).tolist()))
        for _ in range(n_sub):
            bv_prev = d.qvel[bv:bv + 2].copy()
            mujoco.mj_step(m, d)
            v_phys = d.qvel[bv:bv + 3].copy()
            noslip(d)                                           # ボールは滑らない（t1.noslip_step。学習と同じ）
            if CONTACT_TRACE and rec.touch_t is not None and d.time - rec.touch_t <= 0.4 or CONTACT_TRACE and psr.touch_t is not None and rec.touch_t is None and d.time - psr.touch_t > 1.0:
                cs = []                                         # 調べるためだけ：ボールの当たり（相手・めり込み）と、滑らない処理の前後の速さ（11/06）
                for c_ in d.contact[:d.ncon]:
                    if ball_gid in (c_.geom1, c_.geom2):
                        o_ = c_.geom2 if c_.geom1 == ball_gid else c_.geom1
                        if m.geom_bodyid[o_] == 0:
                            continue
                        cs.append([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[o_]), round(float(c_.dist), 4)])
                if cs:
                    pass_info.setdefault("contact_trace", []).append(dict(t=round(d.time, 3), c=cs, v_phys=np.round(v_phys, 3).tolist(),
                                                                          v=np.round(d.qvel[bv:bv + 3], 3).tolist(), b=np.round(d.qpos[bq:bq + 2], 3).tolist()))
            psr.substep(bv_prev, 0.0, not ideal)
            rec.substep(bv_prev, 0.0, psr.touch_t is not None or launched)
            if psr.touch_t is not None and rec.t_roll is None and rec.planned is not None:
                rec.planned["t0"] = psr.touch_t                 # 当たった時刻（足の衝撃）を伝え、予定の道筋をそこから始める
                if KF_RECV:                                     # 受け手のカルマンフィルタを、出し手の狙い（向き・強さ）で始める（回転なし）
                    pp_ = rec.planned
                    if RECV_EYES:                               # 目で見たボールの所から、受け手の走る先へ向かうと仮に置き、速さと向きは目の観測に任せる
                        K_ = rec.kf.x[:2].copy() if rec.kf.x is not None else np.array(scn["ball"], dtype=float)
                        to_ = rec.pos() + rec.vel_w() * 2.5 - K_
                        v_ = 3.0 * to_ / max(np.linalg.norm(to_), 1e-6)
                        rec.bkf.start(psr.touch_t, K_, v_, 3.0 if t1.BALL_NOSLIP else 0.0, sig_p=0.3, sig_v=2.5, sig_w=2.5)
                    else:
                        rec.bkf.start(psr.touch_t, pp_["K"], pp_["u"] * pp_["v0"], pp_["v0"] if t1.BALL_NOSLIP else 0.0, sig_p=0.15, sig_v=0.6, sig_w=0.3)
            if psr.touch_t is not None and rec.t_roll is None:
                rec.start_roll(d.time)                          # パスが出たことを受け手へ伝える
        step += 1
        psr.after_step()
        rec.after_step()
        t = d.time
        bp = d.qpos[bq:bq + 2]
        ball_tr.append(bp.copy())
        min_gap = min(min_gap, float(np.linalg.norm(psr.pos() - rec.pos())))
        kc = getattr(rec, "kf_commit", None)
        if kc is not None and rec.touch_t is None and rec.k_end is not None and t <= rec.k_end:   # 記録：受け手が触れる直前（または蹴る 1 歩の終わり）
            pk = kc.at(t)[0]
            pass_info["pre_touch"] = dict(t=round(t, 2), rel_ball=np.round(rot(-rec.yaw(), bp - rec.pos()), 3).tolist(),
                                          rel_pred=np.round(rot(-rec.yaw(), pk - rec.pos()), 3).tolist(),
                                          k_frac=round((t - rec.k_start) / max(rec.k_end - rec.k_start, 1e-6), 2),
                                          ball_v=round(float(np.linalg.norm(d.qvel[bv:bv + 2])), 2))
        if (pass_plan.get("fixed") and psr.touch_t is not None and "fit" not in pass_info
                and (t >= pass_plan["tm"] + psr.touch_t - pass_plan["t_c"] or rec.touch_t is not None)):
            # （受け手がその時刻より前に触れた時は、触れた時のボールで測る。シュートしたボールを測らないように）
            # 記録：パスが受け手に合ったか（11/05）。出し手が計画した「受け手の蹴る 1 歩の真ん中」の時刻（当たった時刻のずれの分も動かす）に、
            # ボールが計画した所 M（受け手の蹴る足の前）からどれだけずれたか（受け手の走る向きに前・横）と、その時の速さ
            e = d.qpos[bq:bq + 2] - pass_plan["M"]
            pass_info["fit"] = dict(err=round(float(np.linalg.norm(e)), 3), along=round(float(e[0]), 3), lat=round(float(e[1]), 3),
                                    v=round(float(np.linalg.norm(d.qvel[bv:bv + 2])), 2), v_plan=round(float(pass_plan["v_end"]), 2),
                                    t_shift=round(float(psr.touch_t - pass_plan["t_c"]), 3), early=rec.touch_t is not None)
        if rec.k_start is not None and "at_mid" not in pass_info and t >= 0.5 * (rec.k_start + rec.k_end):   # 記録：受け手の蹴る 1 歩の真ん中
            pass_info["at_mid"] = dict(t=round(t, 2), rel_ball=np.round(rot(-rec.yaw(), d.qpos[bq:bq + 2] - rec.pos()), 2).tolist(),
                                       ball_v=round(float(np.linalg.norm(d.qvel[bv:bv + 2])), 2), plan_tm=round(pass_plan.get("tm", -1), 2),
                                       rec_x=round(float(rec.pos()[0]), 2), plan_M=np.round(pass_plan.get("M", [0, 0]), 2).tolist(),
                                       rec_v_cmd=rec.log.get("v_cmd"), v_r_plan=round(pass_plan.get("v_r", 0), 2),
                                       rec_v_mean=round(float(np.mean([v for tt, v in rec.hist[-100:]])), 2))
        if not ideal and psr.touch_t is not None and t - psr.touch_t <= 5.0 and step % 10 == 0:   # 記録：パスの後のボール（0.2 秒ごと）
            pass_info.setdefault("ball_after", []).append([round(t - psr.touch_t, 2), round(float(np.linalg.norm(d.qvel[bv:bv + 2])), 2),
                                                           round(float(np.linalg.norm(d.qpos[bq:bq + 2] - psr.touch["pos"])), 2), round(float(d.qpos[bq + 2]), 3)])
        if not ideal and psr.touch_t is not None and "pass_dir_deg" not in pass_info and t - psr.touch_t >= TELL_T:
            vb = d.qvel[bv:bv + 2]
            if TELL and rec.planned is not None:            # 出し手が見た本当のパスを伝え、予定の道筋を直す
                e_a, e_v, e_p = TELL_ERR
                a_ = np.arctan2(vb[1], vb[0]) + np.radians(e_a) * tell_rng.standard_normal()
                v0_ = float(np.linalg.norm(vb)) + e_v * tell_rng.standard_normal()
                u_ = np.array([np.cos(a_), np.sin(a_)])
                b_ = d.qpos[bq:bq + 2] + e_p * tell_rng.standard_normal(2)
                rec.planned.update(u=u_, v0=v0_, K=b_ - u_ * kicked_ball(v0_, t - psr.touch_t)[0])
                if KF_RECV:                                     # 伝えられた本当のパスで、カルマンフィルタを始め直す
                    rec.bkf.start(psr.touch_t, rec.planned["K"], u_ * v0_, v0_ if t1.BALL_NOSLIP else 0.0, sig_p=0.08, sig_v=0.2, sig_w=0.3)
                pass_info["told"] = dict(dir_deg=round(float(np.degrees(a_)), 1), v0=round(v0_, 2))
            pass_info.update(pass_speed=round(float(np.linalg.norm(vb)), 2), pass_dir_deg=round(float(np.degrees(np.arctan2(vb[1], vb[0]))), 1),
                             pass_from=np.round(psr.touch["pos"], 2).tolist())
        if not ideal and rec.touch_t is not None and "pass_dist" not in pass_info and psr.touch_t is not None:
            pass_info["pass_dist"] = round(float(np.linalg.norm(np.array(rec.touch["pos"]) - np.array(psr.touch["pos"]))), 2)
        if rec.touch_t is not None and t - rec.touch_t <= 0.3:   # 記録：シュートの強さと向き（受け手が触れて 0.3 秒の間の最大の速さ）
            vb3 = d.qvel[bv:bv + 2]
            sp_ = float(np.linalg.norm(vb3))
            if sp_ > pass_info.get("shot_speed", 0.0):
                g_ = np.array([goal["x"], goal.get("y", 0.0)]) - d.qpos[bq:bq + 2]
                pass_info.update(shot_speed=round(sp_, 2), shot_dir_err=round(float(np.degrees(
                    np.arctan2(vb3[1], vb3[0]) - np.arctan2(g_[1], g_[0]))), 1), shot_goal_dist=round(float(np.linalg.norm(g_)), 2),
                    shot_in_swing=bool(rec.k_start is not None and rec.k_start - 0.05 <= rec.touch_t <= rec.k_end + 0.05))
        if goal_res and d.qpos[bq] >= goal["x"]:              # ゴールに入ったボールはネットで止める（11/06。転がり摩擦だけのボールは、ネットで
            d.qvel[bv:bv + 6] *= 0.5                         # 跳ね返ると何 m も転がってゴールの外へ戻り、外れたように見えた。判定の後なので結果は変わらない）
        if rec.touch_t is not None and goal_res is None:
            b3 = d.qpos[bq:bq + 3]
            if b3[0] >= goal["x"] + 2 * P.POST_R + t1.BALL_R:
                goal_res = bool(abs(b3[1] - goal.get("y", 0.0)) < P.GOAL_HALF + P.POST_R and b3[2] < P.GOAL_H + 2 * P.POST_R)
                goal_info = dict(goal_t=round(t - rec.touch_t, 2), goal_y=round(float(b3[1]), 2))
            elif t - rec.touch_t > 1.0 and np.linalg.norm(d.qvel[bv:bv + 3]) < 0.05:
                goal_res, goal_info = False, dict(goal_why="届かない", ball_rest=np.round(b3[:2], 2).tolist())
            elif t - rec.touch_t > 10.0:
                goal_res, goal_info = False, dict(goal_why="決まらない")
        if CLOSE_SHOTS and rec.mode in ("kick", "after") and (rec.touch_t is None or t - rec.touch_t <= 0.2):
            pr_, row = rec.pos(), []                         # 受け手が蹴る瞬間：真上から・横（左）から
            for az, el, dist_ in ((90.0, -89.0, 2.2), (90.0, -12.0, 2.6)):
                cam_c.lookat[:] = [pr_[0] + 0.3, pr_[1], 0.3]
                cam_c.distance, cam_c.azimuth, cam_c.elevation = dist_, az, el
                view_c.update_scene(d, camera=cam_c)
                tint_robots(m, view_c.scene)
                row.append(Image.fromarray(view_c.render()))
            im_ = Image.new("RGB", (960, 390), (0, 0, 0))
            im_.paste(row[0], (0, 30)); im_.paste(row[1], (480, 30))
            ImageDraw.Draw(im_).text((8, 4), f"{t:5.2f} 秒  ボール {np.linalg.norm(d.qvel[bv:bv + 2]):.1f} m/s  {'受け手が触れた後' if rec.touch_t is not None else ''}",
                                     fill=(255, 255, 255), font=ImageFont.truetype(P.FONT, 20, index=0))
            close_touch.append(im_)
            if rec.touch_t is None and len(close_touch) > 15:   # 当たる前は直前 0.3 秒だけ残す
                close_touch.pop(0)
        if CLOSE_SHOTS and rec.touch_t is not None and abs(d.qpos[bq] - goal["x"]) < 1.2 and len(close_goal) < 16:
            cam_c.lookat[:] = [goal["x"] + 0.5, goal.get("y", 0.0), 0.0]   # ゴールラインを越える所：ゴールの真上から（上がゴールの奥）
            cam_c.distance, cam_c.azimuth, cam_c.elevation = 9.0, 0.0, -90.0
            view_c.update_scene(d, camera=cam_c)
            tint_robots(m, view_c.scene)
            im_ = Image.new("RGB", (480, 390), (0, 0, 0))
            im_.paste(Image.fromarray(view_c.render()), (0, 30))
            ImageDraw.Draw(im_).text((8, 4), f"{t:5.2f} 秒  ボールの前後 {d.qpos[bq] - goal['x']:+.2f} m（ライン 0）", fill=(255, 255, 255),
                                     font=ImageFont.truetype(P.FONT, 20, index=0))
            close_goal.append(im_)
        if video is not None and step % 2 == 0:
            mid = 0.5 * (psr.pos() + rec.pos())
            cam.lookat[:] = [mid[0] + 3.0, 0.5 * mid[1], 0.5]
            view.update_scene(d, camera=cam)
            tint_robots(m, view.scene)
            frame = Image.new("RGB", (1600, 1080), (0, 0, 0))
            frame.paste(Image.fromarray(view.render()), (0, 0))
            frame.paste(draw_pass_top(scn, goal, psr, rec, ball_tr, fs), (1280, 0))
            view_g.update_scene(d, camera=cam_g)
            tint_robots(m, view_g.scene)
            frame.paste(Image.fromarray(view_g.render()), (960, 720))
            dr = ImageDraw.Draw(frame)
            dr.text((970, 726), "ゴールの真上から（上が奥）", fill=(255, 255, 255), font=fs)
            dr.text((970, 1050), f"ボールのゴールラインからの前後 {d.qpos[bq] - goal['x']:+.2f} m", fill=(255, 255, 255), font=fs)
            ph = {"wait": "ボールを見る", "run": "蹴る 1 歩を決めて走る", "kick": "蹴る", "after": "蹴った後も走る"}
            dr.text((20, 728), f"{t:5.1f} 秒\n出し手（{'左' if p_side == 0 else '右'}足）：{ph[psr.mode]}　受け手（{'左' if r_side == 0 else '右'}足）：{ph[rec.mode]}",
                    fill=(255, 255, 255), font=fb)
            dr.text((20, 812), f"パスとシュート（{label}）", fill=(140, 220, 255), font=fs)
            dr.text((20, 844), f"ボールの速さ {np.linalg.norm(d.qvel[bv:bv + 2]):.2f} m/s　出し手 {psr.v_now:.2f} m/s　受け手 {rec.v_now:.2f} m/s",
                    fill=(255, 255, 255), font=fs)
            x_ = 20
            for txt, col in (("赤＝出し手", (255, 90, 90)), ("　", (0, 0, 0)), ("青＝受け手", (150, 200, 255)), ("　", (0, 0, 0)), ("橙＝ボール", (255, 140, 0))):
                dr.text((x_, 920), txt, fill=col, font=fb)
                x_ += fb.getlength(txt)
            if pass_info.get("pass_speed") is not None:
                dr.text((20, 876), f"パスの速さ {pass_info['pass_speed']:.1f} m/s", fill=(255, 230, 80), font=fs)
            if goal_res is not None:
                dr.text((20, 1000), "ゴール！（ゴールラインを越えた）" if goal_res else "外れ", fill=(255, 220, 80) if goal_res else (255, 90, 90), font=fb)
            video.append_data(np.asarray(frame))
        done_p = psr.fell or (psr.t_after is not None and t - psr.t_after >= P.AFTER_RUN)
        done_r = rec.fell or (rec.t_after is not None and t - rec.t_after >= P.AFTER_RUN and goal_res is not None)
        t_pass_ = scn["t_pass"] if ideal else psr.touch_t
        if ideal:
            done_p = True
        if (done_p and done_r) or rec.fell or t > 24.0 or (t_pass_ is None and t > 12.0) \
                or (t_pass_ is not None and t >= t_pass_ and rec.touch_t is None and t > t_pass_ + 8.0):
            break

    rp_, rr = psr.result(), rec.result()
    pass_ok = rec.touch_t is not None and rec.first_body == rec.kick_foot
    r = dict(passer=rp_, receiver=rr, **pass_info, min_gap=round(min_gap, 2), goal=bool(goal_res), **goal_info,
             p_side=rp_["side"], r_side=rr["side"])
    pc = {k: True for k in ("foot", "running", "stable", "no_double")} if ideal else rp_["checks"]
    checks = dict(pass_foot=pc["foot"], pass_running=pc["running"], pass_stable=pc["stable"],
                  pass_no_double=pc["no_double"], pass_reached=bool(pass_ok),
                  shot_foot=rr["checks"]["foot"], shot_running=rr["checks"]["running"], shot_stable=rr["checks"]["stable"],
                  shot_no_double=rr["checks"]["no_double"], goal=bool(goal_res), no_collision=min_gap >= MIN_GAP)
    r["checks"] = {k: bool(v) for k, v in checks.items()}
    r["ok"] = all(r["checks"].values())
    if CLOSE_SHOTS:                                         # 寄りの絵を、場面ごとに 1 枚の一覧と、ゆっくりの動画に
        nm0 = (label or "scene").replace(" ", "")
        Path(CLOSE_SHOTS).mkdir(parents=True, exist_ok=True)
        for nm, fr_, cols in (("touch", close_touch, 2), ("goal", close_goal, 3)):
            if not fr_:
                continue
            W_, H_ = fr_[0].size
            sh_ = Image.new("RGB", (W_ * cols, H_ * ((len(fr_) + cols - 1) // cols)))
            for k_, f_ in enumerate(fr_):
                sh_.paste(f_, ((k_ % cols) * W_, (k_ // cols) * H_))
            sh_.save(f"{CLOSE_SHOTS}/{nm0}_{nm}.png")
            fr_[0].save(f"{CLOSE_SHOTS}/{nm0}_{nm}.gif", save_all=True, append_images=fr_[1:], duration=250, loop=0)
    psr.eyes.close()
    rec.eyes.close()
    return r


TINT_PASS, TINT_RECV = np.array([1.0, 0.32, 0.32]), np.array([0.35, 0.62, 1.0])   # 動画の中の出し手（赤）・受け手（青）の色


def tint_robots(m, scene):
    """動画のカメラの絵だけ、出し手を赤・受け手を青にする（ロボットの目の絵は変えない。目は橙のボールを探すので。11/06）。"""
    root = m.body_rootid[m.geom_bodyid]
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if g.objtype != mujoco.mjtObj.mjOBJ_GEOM or g.objid < 0:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, root[g.objid]) or ""
        if name == "Trunk":
            g.rgba[:3] = g.rgba[:3] * TINT_PASS
        elif name == "b_Trunk":
            g.rgba[:3] = g.rgba[:3] * TINT_RECV


def draw_pass_top(scn, goal, psr, rec, ball_tr, font, size=(320, 720)):
    """上から見た図（上がゴールの向き）：ゴール・2 台の跡と今の位置・ボールの跡。"""
    W, H = size
    x_lo, x_hi = -1.0, goal["x"] + 2.2
    y_max = max([abs(float(a.pos()[1])) for a in (psr, rec)] + [abs(scn["p0"][1]), 7.0]) + 1.0
    sc = min(H / (x_hi - x_lo), W / (2 * y_max))
    px = lambda p: (W / 2 - p[1] * sc, H - (p[0] - x_lo) * sc)  # noqa: E731
    im = Image.new("RGB", (W, H), (24, 70, 30))
    dr = ImageDraw.Draw(im)
    for xg in range(int(np.ceil(x_lo)), int(x_hi) + 1):
        dr.line([px((xg, -20)), px((xg, 20))], fill=(34, 84, 40))
    gx, gy = goal["x"], goal.get("y", 0.0)
    dr.line([px((gx, -20)), px((gx, 20))], fill=(235, 235, 235), width=2)
    for sg in (-1, 1):
        u, v = px((gx, gy + sg * P.GOAL_HALF))
        dr.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(255, 255, 255))
    # 色：出し手＝赤、受け手＝青、ボール＝橙（3D の絵のボールと同じ）。出し手を薄い橙にしていた時は、ボールの道筋と
    # 見分けにくく、ゴールラインを越えたボールの線が出し手に見えた（11/06）
    if len(ball_tr) > 1:
        dr.line([px(q) for q in ball_tr], fill=(255, 140, 0), width=2)
        u, v = px(ball_tr[-1])
        dr.ellipse([u - 5, v - 5, u + 5, v + 5], fill=(255, 140, 0), outline=(255, 255, 255))
    for a, col in ((psr, (255, 90, 90)), (rec, (150, 200, 255))):
        if len(a.tr) > 1:
            dr.line([px(q) for q in a.tr], fill=col, width=1)
        f_ = np.array([np.cos(a.yaw()), np.sin(a.yaw())]); l_ = np.array([-f_[1], f_[0]]); p_ = a.pos()
        dr.polygon([px(p_ + f_ * 0.6), px(p_ - f_ * 0.3 + l_ * 0.3), px(p_ - f_ * 0.3 - l_ * 0.3)], fill=col, outline=(255, 255, 255))
    if psr.aim_fn is not None and psr.touch_t is None:
        u, v = px(psr.aim_fn(psr.d.time))
        dr.line([(u - 6, v - 6), (u + 6, v + 6)], fill=(255, 230, 80), width=2)
        dr.line([(u - 6, v + 6), (u + 6, v - 6)], fill=(255, 230, 80), width=2)
    dr.rectangle([0, 0, W, 74], fill=(0, 0, 0))
    dr.text((8, 2), "上から見た図（上がゴール）", fill=(255, 255, 255), font=font)
    x_ = 8
    for txt, col in (("赤＝出し手", (255, 90, 90)), ("・", (255, 255, 255)), ("青＝受け手", (150, 200, 255))):
        dr.text((x_, 25), txt, fill=col, font=font)
        x_ += font.getlength(txt)
    x_ = 8
    for txt, col in (("橙＝ボール", (255, 140, 0)), ("・", (255, 255, 255)), ("× 狙う所", (255, 230, 80))):
        dr.text((x_, 48), txt, fill=col, font=font)
        x_ += font.getlength(txt)
    return im


SETTING_PREFIXES = ("PASS_", "ADAPT_", "BALL_", "EYE_", "KF_", "KICK_", "OBS_", "PLAY_", "RECV_", "PLAN_", "THRU_", "CLOSE_", "CONTACT_")


def _git_head():
    """今のコミット（と、まだコミットしていない変更があるか）。"""
    import subprocess
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()
        return h + ("（変更あり）" if dirty else "")
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="kick5b")
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--random", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    ap.add_argument("--mirror_scene", action="store_true")
    ap.add_argument("--phase0", type=float, default=0.0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ideal", action="store_true", help="理想的な横パスの試し（出し手は蹴らず、ボールを決めた速さで真横から転がす）")
    ap.add_argument("--real", action="store_true", help="本物のパス：出し手が受け手に合わせて、自分の足で蹴る（P2）")
    ap.add_argument("--thru", action="store_true", help="スルーパス：受け手の前の空いた所へ約 6 m/s、受け手が追いつく（P2-B。--real と一緒に）")
    ap.add_argument("--adapt", action="store_true", help="相手に合わせるパス：受け手の位置を広く変え、速さを受け手までの道のりで決める（11/05。--real と一緒に）")
    ap.add_argument("--pass_name", default=None, help="出し手の方策（速さの目標を観測に持つもの。例 pass3）")
    args = ap.parse_args()
    out = Path(args.out or ROOT / "out" / f"pass_{args.name}")
    out.mkdir(parents=True, exist_ok=True)
    policy, cfg, _ = P.pl.load(args.name, args.params)
    pass_policy, pass_cfg = (P.pl.load(args.pass_name, "params.pkl")[:2]) if args.pass_name else (None, None)
    if RECV_FAR_NAME:
        FAR_POLICY[0] = P.pl.load(RECV_FAR_NAME, "params.pkl")[0]
    rng = np.random.default_rng(args.seed)
    res = []
    for i in range(args.random):
        scn = (scenario_adapt(rng) if args.adapt else scenario_thru(rng) if args.thru else scenario_real(rng)) if args.real else (scenario_ideal(rng) if args.ideal else scenario(rng))
        if args.only is not None and i not in args.only:
            continue
        if args.mirror_scene:
            scn = mirror(scn)
        wr = P.video_writer(out / f"pass_s{args.seed}_{i:02d}{'_mirror' if args.mirror_scene else ''}.webm", fps=25) if args.video else None
        r = run_pass(scn, policy, cfg, wr, label=f"{args.name}・種 {args.seed} の {i + 1}{'・左右反転' if args.mirror_scene else ''}", phase0=args.phase0, pass_policy=pass_policy, pass_cfg=pass_cfg)
        if wr is not None:
            wr.close()
        r.update(scene=i, seed=args.seed, mirror=args.mirror_scene, scn={k: (np.round(v, 2).tolist() if isinstance(v, tuple) else v) for k, v in scn.items()})
        res.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    summ = dict(n=len(res), ok=sum(r["ok"] for r in res))
    for k in (res[0]["checks"] if res else {}):
        summ[k] = sum(bool(r["checks"][k]) for r in res)
    print(json.dumps(dict(seed=args.seed, **summ), ensure_ascii=False))
    # 再現できるように、コマンドと、場面の試しが読む環境変数を結果に残す（11/06）
    env_ = {k: v for k, v in sorted(os.environ.items()) if k.startswith(SETTING_PREFIXES)}
    settings = dict(argv=sys.argv, env=env_, git=_git_head())
    json.dump(dict(results=res, summary=summ, settings=settings), open(out / f"results_s{args.seed}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
