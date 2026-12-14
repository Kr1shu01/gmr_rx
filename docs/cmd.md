# LingLong2 重定向命令

工作目录：`~/codeme/gmr`，环境：`conda activate gmr`。

机器人：`--robot linglong2_xsens`  
模型：`assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml`（22 DoF：腿 12 + 腰 2 + 臂 8）  
输出：`dataset/linglong2_pkl/`、`dataset/json/linglong2/`

## 用哪套数据

用 **Xsens `NewSession-007bao.bvh`**，一共 **7** 段：

| 动作 | 帧 | pkl |
|---|---|---|
| 正常走 | 100–362 | `NewSession-007bao_walk.pkl` |
| 慢走 | 1556–1923 | `NewSession-007bao_slowwalk.pkl` |
| 快走 | 2365–2711 | `NewSession-007bao_quickwalk.pkl` |
| 慢退 | 3480–3768 | `NewSession-007bao_slowback.pkl` |
| 后退 | 3838–4028 | `NewSession-007bao_back.pkl` |
| 横移 | 4690–4900 | `NewSession-007bao_ywalk.pkl` |
| 转弯 | 5397–5888 | `NewSession-007bao_rotate.pkl` |

LAFAN 没有横移，不适合这一套。

---

## 1. 重定向

```bash
cd ~/codeme/gmr
conda activate gmr

# 正常走
python -m scripts.bvh_yuhan_to_robot_linglong \
  --bvh_file dataset/yuhanbvh/NewSession-007bao.bvh \
  --robot linglong2_xsens \
  --save_path dataset/linglong2_pkl/NewSession-007bao_walk.pkl \
  --rate_limit --start_frame 100 --end_frame 362 --render

# 慢走
python -m scripts.bvh_yuhan_to_robot_linglong \
  --bvh_file dataset/yuhanbvh/NewSession-007bao.bvh \
  --robot linglong2_xsens \
  --save_path dataset/linglong2_pkl/NewSession-007bao_slowwalk.pkl \
  --rate_limit --start_frame 1556 --end_frame 1923 --render

# 快走
python -m scripts.bvh_yuhan_to_robot_linglong \
  --bvh_file dataset/yuhanbvh/NewSession-007bao.bvh \
  --robot linglong2_xsens \
  --save_path dataset/linglong2_pkl/NewSession-007bao_quickwalk.pkl \
  --rate_limit --start_frame 2365 --end_frame 2711 --render

# 慢退
python -m scripts.bvh_yuhan_to_robot_linglong \
  --bvh_file dataset/yuhanbvh/NewSession-007bao.bvh \
  --robot linglong2_xsens \
  --save_path dataset/linglong2_pkl/NewSession-007bao_slowback.pkl \
  --rate_limit --start_frame 3480 --end_frame 3768 --render

# 后退
python -m scripts.bvh_yuhan_to_robot_linglong \
  --bvh_file dataset/yuhanbvh/NewSession-007bao.bvh \
  --robot linglong2_xsens \
  --save_path dataset/linglong2_pkl/NewSession-007bao_back.pkl \
  --rate_limit --start_frame 3838 --end_frame 4028 --render

# 横移
python -m scripts.bvh_yuhan_to_robot_linglong \
  --bvh_file dataset/yuhanbvh/NewSession-007bao.bvh \
  --robot linglong2_xsens \
  --save_path dataset/linglong2_pkl/NewSession-007bao_ywalk.pkl \
  --rate_limit --start_frame 4690 --end_frame 4900 --render

# 转弯
python -m scripts.bvh_yuhan_to_robot_linglong \
  --bvh_file dataset/yuhanbvh/NewSession-007bao.bvh \
  --robot linglong2_xsens \
  --save_path dataset/linglong2_pkl/NewSession-007bao_rotate.pkl \
  --rate_limit --start_frame 5397 --end_frame 5888 --render
```

## 2. vis pkl

```bash
python util_func/vis_mj_linglong2.py --motion_file dataset/linglong2_pkl/NewSession-007bao_walk.pkl --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/linglong2_pkl/NewSession-007bao_slowwalk.pkl --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/linglong2_pkl/NewSession-007bao_quickwalk.pkl --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/linglong2_pkl/NewSession-007bao_slowback.pkl --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/linglong2_pkl/NewSession-007bao_back.pkl --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/linglong2_pkl/NewSession-007bao_ywalk.pkl --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/linglong2_pkl/NewSession-007bao_rotate.pkl --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
```

空格暂停，`L`/`K` 变速，左右键单步，`R` 重置，`Q` 退出。

## 3. pkl → json

```bash
python util_func/loong_linglong2_pkl2json.py \
  --pkl dataset/linglong2_pkl/NewSession-007bao_walk.pkl \
  --out dataset/json/linglong2/NewSession-007bao_walk.json

python util_func/loong_linglong2_pkl2json.py \
  --pkl dataset/linglong2_pkl/NewSession-007bao_slowwalk.pkl \
  --out dataset/json/linglong2/NewSession-007bao_slowwalk.json

python util_func/loong_linglong2_pkl2json.py \
  --pkl dataset/linglong2_pkl/NewSession-007bao_quickwalk.pkl \
  --out dataset/json/linglong2/NewSession-007bao_quickwalk.json

python util_func/loong_linglong2_pkl2json.py \
  --pkl dataset/linglong2_pkl/NewSession-007bao_slowback.pkl \
  --out dataset/json/linglong2/NewSession-007bao_slowback.json

python util_func/loong_linglong2_pkl2json.py \
  --pkl dataset/linglong2_pkl/NewSession-007bao_back.pkl \
  --out dataset/json/linglong2/NewSession-007bao_back.json

python util_func/loong_linglong2_pkl2json.py \
  --pkl dataset/linglong2_pkl/NewSession-007bao_ywalk.pkl \
  --out dataset/json/linglong2/NewSession-007bao_ywalk.json

python util_func/loong_linglong2_pkl2json.py \
  --pkl dataset/linglong2_pkl/NewSession-007bao_rotate.pkl \
  --out dataset/json/linglong2/NewSession-007bao_rotate.json
```

## 4. vis json

```bash
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_walk.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_slowwalk.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_quickwalk.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_slowback.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_back.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_ywalk.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_rotate.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
```

## 5. json 镜像

```bash
python util_func/loong_linglong2_json_mirror.py \
  -i dataset/json/linglong2/NewSession-007bao_walk.json \
  -o dataset/json/linglong2/NewSession-007bao_walk_mirror.json

python util_func/loong_linglong2_json_mirror.py \
  -i dataset/json/linglong2/NewSession-007bao_slowwalk.json \
  -o dataset/json/linglong2/NewSession-007bao_slowwalk_mirror.json

python util_func/loong_linglong2_json_mirror.py \
  -i dataset/json/linglong2/NewSession-007bao_quickwalk.json \
  -o dataset/json/linglong2/NewSession-007bao_quickwalk_mirror.json

python util_func/loong_linglong2_json_mirror.py \
  -i dataset/json/linglong2/NewSession-007bao_slowback.json \
  -o dataset/json/linglong2/NewSession-007bao_slowback_mirror.json

python util_func/loong_linglong2_json_mirror.py \
  -i dataset/json/linglong2/NewSession-007bao_back.json \
  -o dataset/json/linglong2/NewSession-007bao_back_mirror.json

python util_func/loong_linglong2_json_mirror.py \
  -i dataset/json/linglong2/NewSession-007bao_ywalk.json \
  -o dataset/json/linglong2/NewSession-007bao_ywalk_mirror.json

python util_func/loong_linglong2_json_mirror.py \
  -i dataset/json/linglong2/NewSession-007bao_rotate.json \
  -o dataset/json/linglong2/NewSession-007bao_rotate_mirror.json
```

## 6. vis 镜像

```bash
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_walk_mirror.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_slowwalk_mirror.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_quickwalk_mirror.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_slowback_mirror.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_back_mirror.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_ywalk_mirror.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
python util_func/vis_mj_linglong2.py --motion_file dataset/json/linglong2/NewSession-007bao_rotate_mirror.json --xml assets/LingLong2.0_20260825/LingLong2_1imu4armdof.xml
```
