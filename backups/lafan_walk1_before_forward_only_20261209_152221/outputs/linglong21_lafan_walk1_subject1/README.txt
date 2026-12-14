这四份 AMP JSON 直接转换自 HTML 的蓝色参考轨迹，未使用实色策略结果，也未重新求解 IK。
保留原切段：walk_turn [3.5,39.5) 秒；backward [39.5,46) 秒，另含两份镜像。
50 Hz HTML 数据插值到 40 Hz；23 个活动关节和原 root 高度保留，头和手腕 8 个关节仍锁零。
各段起始 XY 和 yaw 归零；所有末端坐标和速度按 23 DoF 模型重新计算。
原 HTML 参考有毫米级脚底穿地，本次保留原高度以对齐效果，详见 manifest geometry_checks。
播放：bash /home/rx01204/codeme/gmr/scripts/view_lafan1_walk1_subject1.sh
