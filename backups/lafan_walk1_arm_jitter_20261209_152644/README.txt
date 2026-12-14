按每段中位速度分文件夹，原 JSON 文件内容不变：
slow：walk_03 及镜像，约 0.64 m/s。
medium：walk_02、walk_05 及镜像，约 0.74–0.75 m/s。
fast：walk_01、walk_04 及镜像，约 0.79–0.80 m/s。
慢、中、快是这些片段内部的相对分类，未变速。
按组播放：播放命令末尾加 slow、medium 或 fast；不加则播放全部。

仅保留前向直行：5 个连续片段及对应镜像，共 10 份 AMP JSON。
直接裁剪 HTML 蓝色参考轨迹；保留姿态，不重新求解 IK，不强行拉直，不拼接不连续动作。
walk_01: [4.4,8.4) 秒，4.000 秒
walk_02: [16.1,20.4) 秒，4.300 秒
walk_03: [23.15,26.55) 秒，3.400 秒
walk_04: [29.65,33.2) 秒，3.550 秒
walk_05: [36.65,38.25) 秒，1.600 秒
50 Hz HTML 数据插值到 40 Hz；23 个活动关节和原 root 高度保留，头和手腕 8 个关节仍锁零。
各段起始 XY 和 yaw 归零；所有末端坐标和速度按 23 DoF 模型重新计算。
原 HTML 参考有毫米级脚底穿地，本次保留原高度以对齐效果，详见 manifest geometry_checks。
播放：bash /home/rx01204/codeme/gmr/scripts/view_lafan1_walk1_subject1.sh
