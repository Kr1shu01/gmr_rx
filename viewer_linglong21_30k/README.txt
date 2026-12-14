灵龙 2.1 · 30k 模型播放器（离线版，2026-12-08）

打开：双击 index.html，用 Chrome 或 Edge（火狐也行）。不用联网，不用装任何东西。
整个文件夹要放在一起，不要只拷 index.html。

448 个训练动作 + 32 个训练集外动作。
实色是 30k 模型在仿真里的结果，蓝色半透明是参考动作。

真人行走资料（2026-12-09）
默认进入“真人行走”，共 85 条：12 条原有 LAFAN1 回放，加 73 条真人动捕重定向参考。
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

CMU 脚距修正版 v5：37段重新重定向，按髋宽调整腿部目标、初始化朝向；脚掌真实网格外包络间距至少2.5cm，脚掌网格及足底碰撞体离地至少5mm；每个40Hz输出帧关节变化最多0.20rad。
对比页 cmu69-compare.html 保留修复前结果，并默认显示已安装的修复后结果。修复记录：data/local_walking/cmu69_fix_report.json。

100STYLE Neutral 真人动捕（2026-12-09）
新增 FW/BW/SW/ID/TR1 五个原始真人动捕的重定向参考，使用“100STYLE Neutral”筛选。
按官方 Frame_Cuts.csv 裁掉标定段，60Hz插值为40Hz，保持原动作时长。TR1为完整混合过渡预览，尚未筛成纯步行训练片段。
原始数据：../dataset/100STYLE/Neutral；映射清单：data/local_walking/100style_neutral_manifest.json。
Credit: The 100STYLE Dataset - Ian Mason. License: CC BY 4.0. https://www.ianxmason.com/100style/

HDM05 全向行走
在上方选择 HDM05 或六个步法筛选。309 段真人 BVH 映射到 23 DoF，40 Hz 播放。
覆盖前走、后退、弧线转弯、原地转身、向左不交叉侧移、向右前交叉步。
原始文件 ../dataset/HDM05。映射清单 data/local_walking/hdm05/retarget_manifest.json。
The data used in this project was obtained from HDM05. CC BY-SA 3.0.
https://resources.mpi-inf.mpg.de/HDM05/index.html

HDM05 精选
HDM05 筛选显示演员 bk 的八段精选。原始全集筛选可以查看此前的 309 段。
连续前走由同一录制中重叠 78 帧的两个裁剪恢复，合计 470 个原始帧。
精选清单及每段源文件见 data/local_walking/hdm05/curated_bk.json。
