灵龙 2.1 · 30k 模型播放器（离线版，2026-12-08）

打开：双击 index.html，用 Chrome 或 Edge（火狐也行）。不用联网，不用装任何东西。
整个文件夹要放在一起，不要只拷 index.html。

448 个训练动作 + 32 个训练集外动作。
实色是 30k 模型在仿真里的结果，蓝色半透明是参考动作。

真人行走资料（2026-12-09）
默认进入“真人行走”，共 80 条：12 条原有 LAFAN1 回放，加 68 条真人动捕重定向参考。
游戏 FBX 全部排除。Motion Matching 的 LAFAN1 派生数据、重复 BVH 和转换副本去重。
新动作标为“重定向参考”，尚未运行 30k 策略；原有 480 条策略回放仍保留。
使用“全部”返回完整库，使用 LAFAN1 / Bao / Xing / Xsens 分类筛选；空格播放暂停，左右逐帧，上下切换。
数据清单与筛选依据：data/local_walking/catalog.json。
新增重定向数据：data/local_walking/motions/*.npz。

CMU 69 真人行走补充（2026-12-09）
新增37条官方真人动捕重定向参考，共80条真人行走。使用“CMU 69”筛选。
原ASF/AMC：../dataset/cmu_official/69；清单：data/local_walking/cmu69_manifest.json。
原生120Hz按每3帧采样为40Hz，保留原始时长；头部和手腕锁定，23活动关节。
这些是GMR参考，尚无30k策略跟踪结果。

CMU 映射差异诊断（2026-12-09）
打开 cmu69-compare.html，对齐查看真人原始、原 IK 目标、原机器人映射和5段修正试算。
该页面只读诊断；未替换播放器中的任何原始动作。
69_39/41 检出髋roll极端姿态；试算修复初始化后恢复正常。其余片段仍需按机器人髋宽和接触效果评估。
量化报告：data/cmu69_audit/report.json；生成命令：../scripts/audit_cmu69_mapping.py。
