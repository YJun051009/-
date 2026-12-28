# 面向城市环境的无人机自主感知与导航规划系统

> 华东理工大学 2026 年度“大学生创新创业训练计划”创新训练类项目
> 负责人：姜彦君　指导教师：吕云凯　团队：陈熠铭、金子煜、王鹏翔

本项目面向城市街道等 GNSS 受限、光照/纹理多变、存在动态障碍物的复杂环境，构建“感知—预测—规划—控制”闭环的无人机自主系统。
仓库包含自研核心算法模块（Python 原型 + C++ 基准）、九组可复现实验脚本与原始结果、单元测试、
ROS 2 节点骨架、演示动画与中期检查报告所用图表。

> 说明：中期阶段的定位是“算法原型 + 可复现仿真验证”。真实传感器（Livox MID360 / RealSense D435i）、
> FAST-LIVO2 公开数据集、真实图像检测器与实机飞行实验**尚未完成**，本文档不对其作已完成声明。
> 逐项完成度对照见 [`docs/进展与完成度说明.md`](docs/进展与完成度说明.md)。

---

## 1. 目录结构

```
.
├── maps/                             # 城市街区仿真场景
│   ├── ego_city.world                # Gazebo 世界文件
│   └── city_test/
│       ├── gen_city.py               # 城市街区生成器（10 栋楼、街宽 3.0 m）
│       └── city_map.txt              # 生成结果（供算法侧读取）
├── sim_src/
│   ├── perception_bridge.py          # 感知 → 局部地图（ROS 2 节点）
│   ├── perception_bridge_fastlio.py  # FAST-LIVO2 里程计接入（ROS 2 节点）
│   ├── ego_to_px4.py                 # ENU ↔ PX4 Offboard 控制桥接节点
│   ├── ego-planner-swarm/            # 原项目 ROS 2 移植版规划器（上游代码）
│   └── uav_autonomy/                 # ★ 自研算法包（不依赖 ROS，可单独运行）
│       ├── fusion.py                 # ① 健康度驱动的多模态融合定位（ESIKF + NIS 门控 + R 自适应）
│       ├── coordinator.py            # ② 动态安全阈值协调器（偏离度 → 安全裕度）
│       ├── imm.py                    # ③ IMM 运动预测（CV / CA / CT±）
│       ├── dbscan.py                 #    点云聚类（DBSCAN）
│       ├── tracker.py                #    航迹管理（IMM 或 CV 跟踪器，用于消融）
│       ├── tracking.py               #    检测关联：匈牙利算法 + ByteTrack 两阶段关联 + MOT 评测
│       ├── world.py                  #    2D 激光雷达仿真（射线—AABB / 射线—圆）、城市地图解析
│       ├── planner.py                #    三次 B 样条局部轨迹优化（SFC 走廊硬约束 + 静态/动态避障）
│       ├── mission.py                #    任务层：TSP 访问顺序（NN / 2-opt / Held-Karp）+ 多机 min-max 分段
│       ├── hashmap.py                #    空间哈希地图 vs 稠密栅格（Python 侧正确性对照）
│       ├── sim.py                    #    闭环仿真（10 Hz 扫描 + 5 Hz 重规划 + 双积分无人机 + 机载定位器）
│       └── metrics.py                #    指标汇总
├── bench/
│   └── voxel_memory.cpp              # ④ 地图数据结构基准：稠密网格 vs 空间哈希 vs 16³ 分块哈希
├── tests/
│   └── test_algorithms.py            # 17 个单元测试（算法正确性 + 闭环冒烟）
├── ros2_ws/
│   └── src/uav_autonomy_ros2/        # ROS 2 (ament_python) 节点骨架：fusion_node / coordinator_node + launch
├── experiments/
│   ├── exp1_fusion_degraded.py       # 实验一：7 类退化场景下的融合定位对比（10 seeds × 40 s）
│   ├── exp2_imm_prediction.py        # 实验二：IMM vs CV vs CA 预测对比（20 seeds）
│   ├── exp4_closed_loop.py           # 实验四：动态障碍物闭环仿真（30 seeds）
│   ├── exp5_end_to_end.py            # 实验五：机载定位退化 → 感知/规划/控制端到端传导（20 seeds）
│   ├── exp6_pred_closed_loop.py      # 实验六：闭环中 CV vs IMM 预测模型消融（30 seeds）
│   ├── exp7_mission_tsp.py           # 实验七：TSP（NN / 2-opt / 精确解）与多机 min-max 任务分配
│   ├── exp8_mot_tracking.py          # 实验八：ByteTrack 风格关联 vs 贪婪最近邻（多目标跟踪指标）
│   ├── exp9_hash_map.py              # 实验九：空间哈希 vs 稠密栅格（Python 侧正确性与时延）
│   ├── make_figures.py               # 由原始 CSV 生成 fig1 ~ fig8
│   ├── make_animation.py             # 生成闭环对比演示动画 docs/figures/demo_closed_loop.gif
│   ├── run_all.sh                    # 一键复现全部实验、测试与绘图
│   └── results/                      # 原始结果（CSV / TXT）
└── docs/
    ├── figures/                      # fig1 ~ fig8 + demo_closed_loop.gif
    └── 进展与完成度说明.md            # 按申报书路线图逐项对照完成情况
```

## 2. 快速开始（复现全部实验）

依赖：Python 3.9+（numpy、matplotlib）、C++17 编译器（clang++ / g++）。**不需要 scipy、不需要 ffmpeg。**

```bash
pip install numpy matplotlib
bash experiments/run_all.sh          # 约 2–4 分钟：实验 1–9 + 单测 + fig1–fig8 + 演示 GIF
```

单项运行示例：

```bash
python3 experiments/exp5_end_to_end.py 20     # 端到端闭环（参数为随机种子数）
python3 experiments/exp8_mot_tracking.py 10
python3 -m unittest discover -s tests -v      # 17 个单元测试
python3 experiments/make_animation.py         # 生成演示 GIF（约 1 分钟）
```

结果写入 `experiments/results/`，图片写入 `docs/figures/`。随机种子全部固定，结果可逐位复现。

> macOS + CommandLineTools 的提示：若 clang++ 链接报 `tapi error: malformed file ...SDK`，
> 说明所选 SDK 有问题，`run_all.sh` 会自动挑选可用的 SDK 逐个探测（见脚本内 `pick_sdk`）。
> Linux 下无需任何额外参数。若 `~/.matplotlib` 不可写，可先 `export MPLCONFIGDIR=/tmp/mpl`。

## 3. 实验设计与结果（全部为实测数据）

### 实验一：退化场景自适应多模态融合（`exp1_fusion_degraded.py`）

* 场景：40 s 轨迹，10 个随机种子；传感器为 LiDAR 里程计与视觉里程计（位置观测，σ=0.08 / 0.15 m），IMU 提供加速度。
* 基线：固定观测噪声 R，无野值处理。本文：NIS 归一化 → 健康度 `h = exp(-max(0, NIS/dof - 1)/κ)` →
  `R_eff = R_nom / max(h, h_min)`，`NIS > 16.27` 直接门控拒绝。
* 结果（RMSE，m）：

| 场景 | 基线 | 本文 | 降幅 |
|---|---|---|---|
| 正常 | 0.0438 | 0.0439 | ≈0 |
| 暗光 | 0.0483 | 0.0484 | ≈0 |
| 无纹理白墙 | 0.3738 | 0.0576 | **−84.6%** |
| 长直走廊 | 0.2841 | 0.1362 | **−52.0%** |
| 快速旋转 | 0.2965 | 0.1132 | **−61.8%** |
| LiDAR 野值 | 0.5913 | 0.1060 | **−82.1%** |
| 复合退化 | 0.4154 | 0.1793 | **−56.8%** |

要点：正常/暗光下几乎无代价；退化与野值场景显著降误差（LiDAR 野值场景最大误差 2.158 m → 0.519 m）。

### 实验二：IMM 机动目标预测（`exp2_imm_prediction.py`）

* 目标轨迹含匀速段与多段协调转弯/加减速机动；观测间隔 0.1 s，σ=0.3 m，20 seeds。
* 结果：1 s 预测 RMSE 从 CV 的 1.0836 m 降到 **0.7715 m（−28.8%）**，2 s 从 2.6471 m 降到 **1.8546 m（−29.9%）**；
  自身定位 RMSE 0.2374 → 0.2106 m；预测失效概率 0.625 → 0.547。模型概率曲线显示机动段 CT 模型概率显著上升。

### 实验三：轻量地图数据结构基准（`bench/voxel_memory.cpp`）

* 100 m × 100 m × 30 m、0.2 m 分辨率（37.5 M 体素），40 万点云。
* 结果：稠密网格 143.05 MiB → 逐体素空间哈希 **4.51 MiB（−96.8%）**、16³ 分块哈希 16.79 MiB（−88.3%）；
  构建耗时 49.91 ms → 13.34 ms；10 万次查询 10.57 ms → 3.07 ms。被占据体素 114 443 个（稀疏率 99.69%）。

### 实验四：城市街道动态障碍物闭环仿真（`exp4_closed_loop.py`）

* 3.0 m 宽街道、4 个与无人机到达时刻对齐的横穿行人；1.1 m/s 飞行 32 m；30 个随机种子。
* 固定安全裕度 0.35 m vs 动态阈值协调器（0.20–0.60 m）：

| 指标 | 固定阈值 | 动态阈值 |
|---|---|---|
| 任务成功率 | 96.7% | **100%** |
| 碰撞率 | 3.3% | **0%** |
| 最差最小安全间隔 / m | −0.026 | **0.391** |
| 最小间隔 P10 / m | 0.501 | 0.523 |
| 平均耗时 / s | 31.50 | 32.28（+2.5%） |
| 最大轨迹偏离 / m | 0.300 | 0.190 |
| 平均安全裕度 / m | 0.350 | 0.233 |
| 确认航迹数（共 4 个目标） | 3.9 | 4.0 |

要点：以 2.5% 的时间代价，把成功率提到 100%、零碰撞，并明显压低最差情形风险。

### 实验五：端到端闭环——机载定位退化传导（`exp5_end_to_end.py`）

把上一轮新增的 `OnboardLocalizer`（ESIKF + 两台里程计 → 估计位姿 `p_hat, v_hat`）接入闭环：
激光扫描、规划与跟踪的起点从“真值位姿”换成“机载估计位姿”，使**定位误差真实传导到感知、规划和控制**。
20 seeds × 6 种配置（定位模式 × 场景）：

| 定位模式 | 场景 | 定位 RMSE / m | 最大误差 / m | 成功率 | 碰撞率 |
|---|---|---|---|---|---|
| 真值（理想） | 正常 | 0 | 0 | 100% | 0% |
| 基线融合 | 正常 | 0.035 | 0.089 | 100% | 0% |
| 本文融合 | 正常 | 0.035 | 0.089 | 100% | 0% |
| 基线融合 | 复合退化 | 1.215 | 2.923 | 75% | 25% |
| 本文融合 | 复合退化 | **0.133** | **0.311** | **100%** | **0%** |
| 基线融合 | LiDAR 野值 | 1.226 | 2.628 | 15% | 85% |
| 本文融合 | LiDAR 野值 | **0.062** | **0.148** | **100%** | **0%** |

要点：正常场景两种融合等价（差异 < 1 mm），退化场景才显出差距；这一实验把创新点 ①（健康度融合）
与任务层指标（成功率、碰撞率）直接连了起来，而不只是位姿 RMSE。见图 5 与 `exp5_traj_*.csv`。

### 实验六：闭环中预测模型消融（`exp6_pred_closed_loop.py`）

30 seeds × 2 模型（CV / IMM）× 2 协调器（固定阈值 / 动态阈值），并统计 1 s 航迹预测误差：

| 预测模型 | 协调器 | 成功率 | 碰撞率 | 1 s 预测 RMSE / m | 确认航迹数 |
|---|---|---|---|---|---|
| CV | 固定 | 96.7% | 3.3% | 0.300 | 3.9 |
| CV | 动态 | 100% | 0% | 0.302 | 4.0 |
| IMM | 固定 | 96.7% | 3.3% | 0.328 | 3.9 |
| IMM | 动态 | 100% | 0% | 0.322 | 4.0 |

诚实结论：本闭环场景中行人全程匀速、预测时域 1 s，**IMM 相对 CV 没有增益（反而差约 7%）**；
IMM 的价值在于机动目标（实验二：1 s 预测 RMSE −28.8%）。项目因此把 IMM 保留为可切换模块，
只在目标出现机动（转弯/加减速）时才启用，而不是宣称它在所有场景都更优。

### 实验七：任务层 TSP 访问顺序与多机分配（`exp7_mission_tsp.py`）

| 目标数 | 方法 | 访问路径长度 / m | 相对精确解差距 | 单次耗时 |
|---|---|---|---|---|
| 8 | NN | 105.95 | +6.67% | 0.008 ms |
| 8 | 2-opt | 100.36 | +1.05% | 0.022 ms |
| 8 | 精确（Held-Karp） | 99.32 | — | 1.43 ms |
| 12 | NN | 125.59 | +8.23% | 0.016 ms |
| 12 | 2-opt | 119.40 | +2.90% | 0.050 ms |
| 12 | 精确（Held-Karp） | 116.04 | — | 43.4 ms |
| 16 | NN / 2-opt | 144.14 / **135.98** | — | 0.017 / 0.096 ms |
| 20 | NN / 2-opt | 164.25 / **151.22** | — | 0.023 / 0.211 ms |

2-opt 相对 NN 的路径缩短随规模为 5.3%(n=8)、4.9%(n=12)、5.7%(n=16)、7.9%(n=20)，
在可求精确解的规模上距最优解仅 1.05%(n=8) / 2.90%(n=12)；精确解（Held-Karp）仅用于小规模校验。
多机（n=20, k=3，20 seeds）：单机 2-opt 路径 151.2 m → 均分策略 makespan 55.05 m →
**min-max DP 分段 47.42 m（−13.9%，相对单机加速 3.19×）**。

### 实验八：多目标跟踪关联（`exp8_mot_tracking.py`）

10 seeds，6 个行人 + 4 处遮挡窗（遮挡时 60% 漏检、40% 退化为低分检测、加 0.15 m 噪声、5% 低分虚警）：

| 关联器 | MOTA | IDF1 | ID 切换 | 召回率 | 精确率 | FN / FP |
|---|---|---|---|---|---|---|
| 贪婪最近邻（仅高分） | 0.809 | 0.440 | 20.8 | 0.820 | 1.000 | 323 / 0 |
| ByteTrack 风格（两阶段高分+低分） | **0.860** | **0.561** | **14.2** | 0.868 | 1.000 | 237 / 0.1 |

要点：把低分检测用于“续接”已有航迹（第二阶段关联）而不是直接丢弃，遮挡期 ID 切换减少约 32%，IDF1 +27.6%。
匈牙利分配为纯 numpy 实现（Jv 增广路），不依赖 scipy。

### 实验九：空间哈希 vs 稠密栅格（Python 侧，`exp9_hash_map.py`）

沿实验四街区轮廓 0.1 m 采样（1640 个占据点，0.25 m 分辨率）建图，5000 次随机查询：
`nearest_distance` 两种结构一致率 **100%**，`is_free` 均为 0.0015 ms/次。

诚实结论：Python 原型中 `dict` 每体素约 56 B 开销、逐环搜索为纯 Python 循环，因此**稠密数组反而更快、内存更小**；
稀疏结构的优势以 C++ 基准为准（实验三：143.05 MiB → 4.51 MiB、查询 10.57 → 3.07 ms）。
本实验的作用是验证 Python 侧两套结构的**接口一致性与数值一致性**，为后续替换做准备。

图示见 `docs/figures/fig1_fusion_degraded.png` ~ `fig8_mot.png`；
演示动画 `docs/figures/demo_closed_loop.gif`（seed=1，基线 vs 本文，复合退化 + 动态协调器）：

![闭环对比演示](docs/figures/demo_closed_loop.gif)

## 4. ROS 2 节点骨架（`ros2_ws/`）

`ros2_ws/src/uav_autonomy_ros2/` 是 ament_python 包，把自研算法挂到 ROS 2 图上：

* `fusion_node`：订阅 `/uav/lidar_odom`、`/uav/visual_odom`（`nav_msgs/Odometry`），
  用 ESIKF + `SensorHealthTracker` + `update_with_health` 融合，发布 `/uav/fused_pose`
  （`PoseWithCovarianceStamped`）与 `/uav/sensor_health`（`Float32MultiArray`）。
* `coordinator_node`：订阅 `/uav/traj_deviation`，按偏离度自适应输出 `/uav/safety_margin`。
* `launch/pipeline.launch.py` 同时拉起两个节点。

构建方式（需 ROS 2 Humble 环境）：

```bash
cd ros2_ws && colcon build --packages-select uav_autonomy_ros2
source install/setup.bash && ros2 launch uav_autonomy_ros2 pipeline.launch.py
```

> **状态说明**：该包只是代码骨架，**尚未在 ROS 2 环境编译运行**、也未在 PX4/Gazebo 中联调；
> 主链路中的消息类型与话题名需与 `ego-planner-swarm` 移植版对齐后进一步验证。

## 5. 与申报书创新点的对应关系

| 创新点 | 申报书描述 | 对应代码 | 验证实验 |
|---|---|---|---|
| ① 动态权重多模态融合 | 传感器健康度评估 → 观测噪声 R 自适应缩放 + NIS 门控 | `uav_autonomy/fusion.py`（`update_with_health`） | 实验一（图 1）、实验五（图 5） |
| ② 动态阈值协调器 | 安全阈值随轨迹偏离度/环境风险自适应调整 | `coordinator.py` + `planner.py` + `sim.py` | 实验四（图 4）、实验六（图 6） |
| ③ IMM 运动预测 | CV/CA/CT 多模型交互式估计预测动态障碍物 | `imm.py` + `tracker.py` + `tracking.py` | 实验二（图 2）、实验六、实验八（图 8） |
| ④ 模块化 ROS 2 架构与轻量地图 | 模块解耦、空间哈希地图降内存 | `ros2_ws/`、`bench/voxel_memory.cpp`、`hashmap.py` | 实验三（图 3）、实验九 |
| （扩展）任务级规划 | 多目标访问顺序与多机时间均衡 | `mission.py` | 实验七（图 7） |

## 6. 当前局限与下一步

* `fusion.py` 中传感器为抽象模型（位置观测 + 噪声/野值率），**尚未**接入 FAST-LIVO2 的真实输出；
  下一步把健康度机制挂到 FAST-LIVO2 位姿/协方差上，在公开数据集复现。
* 动态目标检测使用 2D 激光雷达 + DBSCAN + 几何聚类，**真实图像检测器（YOLOv8）未接入**；
  实验八的检测输入为带遮挡/低分/虚警的概率化仿真，用于验证关联算法本身。
* 闭环中 IMM 相对 CV 无增益（实验六），仅在机动目标（实验二）有效；需要引入机动场景的闭环实验再评估。
* ROS 2 节点未在 ROS 2 / PX4 / Gazebo 下编译运行；`sim_src/ego-planner-swarm` 为上游移植代码，接口尚未与本包联调。
* 实机平台（Livox MID360、RealSense D435i、机载算力）采购与飞行实验排期进度滞后，均**未开始**。
* 参考的上游开源项目（EGO-Planner-Swarm、FAST-LIVO2、GCOPTER 等）遵循各自原有开源协议，本仓库仅包含
  自行编写的算法模块与仿真/实验代码；`sim_src/ego-planner-swarm/` 版权归原作者所有。

## 7. 运行环境

* 开发与实验：macOS (arm64) + Python 3.9/3.12（numpy 2.x、matplotlib 3.x）+ clang++ (C++17)
* ROS 2 部分：设计目标为 ROS 2 Humble + PX4 SITL + Gazebo（与上游 `ego-planner-swarm` 一致），当前未验证
