# LingLong2 机器人资产说明

---

## 核心对比


| 项目           | 1imu4armdof     | 2imu4armdof | 1imuNoarm | 2imuNoarm   | 1imu / 2imu（全身） |
| ------------ | --------------- | ----------- | --------- | ----------- | --------------- |
| **可控 DoF**   | 22              | 22          | 14        | 14          | 30              |
| **腿**        | 12              | 12          | 12        | 12          | 12              |
| **腰**        | 2               | 2           | 2         | 2           | 2               |
| **臂（肩×3+肘）** | 8               | 8           | fixed     | fixed       | 8               |
| **头 / 腕**    | fixed           | fixed       | fixed     | fixed       | revolute（全开）    |
| **骨盆 IMU**   | `imu_pelvis`    | 同左          | 同左        | 同左          | 同左              |
| **胸腔 IMU**   | 无               | `imu_upper` | 无         | `imu_upper` | 同左              |
| **关节命名**     | 无 `_joint` 后缀   | 同左          | 同左        | 同左          | 同左              |
| **颜色**       | 银 + 黑           | 银 + 黑       | 银 + 黑     | 银 + 黑       | 银 + 黑           |
| **碰撞体**      | 简化 cylinder/box | 同左          | 同左        | 同左          | 同左              |


---

- **IMU**：`1imu` = 仅骨盆；`2imu` = 骨盆 + 胸腔
- **变体**：`4armdof` = 22 DoF（臂 4×2 + 腿 + 腰，无头/腕）；`Noarm` = 14 DoF（仅腿 + 腰，臂固定）；无后缀 = **30 DoF 全身**
- **命名已统一**：6 套资产的 IMU site/link、关节名、MuJoCo sensor 名均与 `LingLong2_1imu` / `LingLong2_2imu` 对齐
- **6 套资产在共有 link 上的 mass 与 inertia 数值完全一致**



### URDF


| 类型                 | 名称                                                         |
| ------------------ | ---------------------------------------------------------- |
| 骨盆 IMU link        | `imu_pelvis_link`                                          |
| 骨盆 IMU fixed joint | `imu_pelvis`（parent: `base_link`, origin `0 0 0`）          |
| 胸腔 IMU link        | `imu_upper_link`（仅 2imu 系列）                                |
| 胸腔 IMU fixed joint | `imu_upper`（parent: `waist_pitch_link`, origin `0 0 0.18`） |
| 可控关节               | `left_hip_pitch`, `waist_yaw`, `left_shoulder_yaw` 等       |




### XML


| 类型                  | 名称                                                                               |
| ------------------- | -------------------------------------------------------------------------------- |
| Site                | `imu_pelvis`；`imu_upper`                                                         |
| 骨盆传感器               | `pelvis-orientation`, `pelvis-angular-velocity`, `pelvis-linear-acceleration`, … |
| 胸腔传感器               | `upper-orientation`, `upper-angular-velocity`, `upper-linear-acceleration`       |
| Hinge joint / motor | 与 URDF 同名，如 `waist_yaw`                                                          |


---

