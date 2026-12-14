HDM05 行走动作，共 483 段、32 个动作类别、5 名演员，120 Hz。
常规方向和原地踏步 369 段，拖步和轻步变体单独存放。

forward  前向直走  94 段
backward  后退  30 段
walk_turn  左右弧线和半圆转弯  64 段
turn_in_place  左右原地转身  60 段
side_non_cross_step  不交叉侧移  32 段
side_cross_step  前交叉侧步  29 段
walk_in_place  原地踏步  60 段
walking_variants/shuffle  拖步变体  51 段
walking_variants/sneak  轻步变体  63 段

文件保留 MotionAug 作者发布的 BVH 内容及原名。分组和动作类别可查 clips.csv。
该版本的普通不交叉侧移是向左，前交叉侧步是向右。左右转身和左右弧线均有实录。
官方整段录制还列有前后交替交叉步，此 BVH 剪辑包没有对应类别。
官方站点返回 HTTP 403，当前收录为 BVH 转换版。

The data used in this project was obtained from HDM05.
M. Müller, T. Röder, M. Clausen, B. Eberhardt, B. Krüger, A. Weber.
Documentation Mocap Database HDM05. Technical Report CG-2007-2, Universität Bonn, 2007.
Official site: https://resources.mpi-inf.mpg.de/HDM05/index.html
BVH source: https://github.com/meaten/MotionAug-CVPR2022/blob/main/prepare_data.sh
License: https://creativecommons.org/licenses/by-sa/3.0/
