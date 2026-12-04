<div align="center">

# BloomDreamer

**基于世界模型强化学习的无人水面艇自主围圈蓝藻水华**

**Autonomous Cyanobacterial Bloom Encirclement by World-Model Reinforcement Learning on an Unmanned Surface Vehicle**

Tianwei Mu<sup>1,2</sup>, Bolin Shen<sup>1</sup>, Wenhong Wang<sup>2</sup>, Jihai Liu<sup>2</sup>, Qing Luo<sup>3</sup>, Min Xiao<sup>3</sup>, Jun Li<sup>1</sup>, Hui Yang<sup>1</sup>, Mingzhe Yuan<sup>2,4</sup>, Manhong Huang<sup>5</sup>

<sup>1</sup>沈阳建筑大学&nbsp;&nbsp;&nbsp;<sup>2</sup>广州工业智能研究院&nbsp;&nbsp;&nbsp;<sup>3</sup>沈阳大学&nbsp;&nbsp;&nbsp;<sup>4</sup>中国科学院沈阳自动化研究所&nbsp;&nbsp;&nbsp;<sup>5</sup>东华大学

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE) [![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-2C5AA0?logo=ros&logoColor=white)](https://docs.ros.org/en/jazzy/) [![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-1B2A3A)](https://gazebosim.org/) [![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Platform](https://img.shields.io/badge/Platform-Ubuntu%2024.04%20%7C%20WSL2-4C8C2B)](https://ubuntu.com/desktop/wsl) [![Vehicle](https://img.shields.io/badge/Vehicle-WAM--V%2016%20(VRX)-1F6F8B)](https://github.com/osrf/vrx)

[**English**](./README.md) &nbsp;|&nbsp; [**简体中文**](./README_zh.md) &nbsp;|&nbsp; [文档](./DOCUMENTATION.md) &nbsp;|&nbsp; [训练命令](./TRAINING_COMMANDS.md) &nbsp;|&nbsp; [引用](#引用)

*Research Article，投稿至 Environmental Science & Technology（审稿中）*

</div>

<img src="assets/demo_hero.gif" alt="动画：学习得到的策略在仿真湖泊的真实感场上贴着边界绕水华斑块环行" width="100%">

<p align="center"><b>学习得到的策略自主围圈蓝藻水华斑块。</b>马迪讷湖（Lake Madine）仿真中真实感场上一次 2,400 步任务的俯视图：无人艇（▲）从一个水华斑块（★ 出发点）出发，贴着斑块边界环行直至任务结束，累计回报为正（支撑材料视频 S4）。红色虚线为水华轮廓，白色尾迹为最近 90 个控制步的轨迹。</p>

## 概述

BloomDreamer 是一个世界模型强化学习框架，使无人水面艇（USV）**仅凭艇载感知，就能自主发现、接近并围圈蓝藻水华斑块**。围圈把水华边界转化为可量化的范围（面积、周长、漂移），这是固定断面采样和反应式梯度跟随所不能提供的。策略始终看不到浓度场：它通过 541 线虚拟激光雷达、荧光仪读数、自身速度和航向来感知水华。

该框架在 Gazebo Harmonic 的马迪讷湖（法国）仿真环境中、基于 Virtual RobotX（VRX）的 WAM-V 16 无人艇开发并评测。本仓库包含得出论文全部结果的代码：仿真环境、世界模型与策略训练、部署包装层、评测程序，以及轨迹级验证。

- **解耦的世界模型。** 两个循环状态空间模型（Dual-RSSM）把*平台动力学*与*水华感知*分开建模，并把 547 维观测压缩为 60 维潜状态。动力学 RSSM 预训练后冻结；环境 RSSM 在场条件变化时微调。
- **用想象代替试错。** Actor 和 Critic 在世界模型的 15 步想象轨迹上训练。稠密的角进度奖励让围圈在这段短视界内可见，行为克隆锚则让策略在精炼过程中保持稳定。
- **部署期的监督。** 一个只读取艇载扫描、荧光仪和位姿的包装层检测漂移并使艇重新锚定，在长任务中引导它逐个斑块推进。
- **独立的验证。** 每条轨迹的凸包都与真值水华场比对。这一*围合度*指标能揭露圈数和回报都发现不了的奖励作弊。
- **结果。** 2,400 步任务围合度 68.0%，与可查询真值梯度的特权专家（69.3%）相当；4,800 步任务加斑块递进和三策略集成时达到 **74.4% 围合度和 95% 任务成功率**（专家为 64.2% 和 90%）；在含背景浓度的真实感场上，重锚定把围合度从 19.1% 提高到 58.1%。

## 框架

<p align="center"><img src="assets/fig1_framework.png" alt="BloomDreamer 框架：感知、建模、行动、想象" width="64%"></p>

**论文图 1。** (a) **感知。** 无人艇在马迪讷湖仿真中围圈水华，量程 20 m 的 270° 虚拟激光雷达提供边界距离，另有航向和速度。(b) **建模。** Dual-RSSM 世界模型把两路信息融合为一个潜状态。(c) **行动。** Actor 把该状态转换为左右推力；部署包装层在约 8% 的步中对艇重新锚定。(d) **想象。** Actor 和 Critic 在世界模型的 15 步想象轨迹上训练，使用想象奖励、λ-回报和行为克隆锚。

| 模块 | 输入 | 作用 | 规模 |
| :--- | :--- | :--- | :--- |
| 动力学 RSSM（Dynamics RSSM） | 先验潜状态、推进器动作；后验另含艇体速度 | 艇如何运动；预训练 150 轮后冻结 | 200 维 GRU 状态 + 30 维随机潜变量 |
| 环境 RSSM（Environment RSSM） | 先验潜状态、艇体速度；后验另含 544 维感知流 | 艇周围是什么；KL 平衡的微调 | 200 维 GRU 状态 + 30 维随机潜变量 |
| Actor | 60 维联合潜状态 | [−1, 1] 内的左右推力，tanh 压缩的高斯策略 | 60 → 200 → 200 → 2 |
| Critic | 60 维联合潜状态 | 价值估计，two-hot 离散化与 EMA 目标网络 | 60 → 200 → 200 → 255 |
| 奖励集成 | 60 维联合潜状态 | 五个头取平均，并截断到物理范围 | 5 ×（60 → 200 → 200 → 255） |

**观测（547 维）。** 541 个激光雷达距离，覆盖 270° 前向扇区，角间隔 0.5°，取水华阈值的首次穿越距离并除以 20 m 归一化；由激光雷达和荧光仪得到的到水华边界的符号距离（1 维）；航向 (sin ψ, cos ψ)（2 维）；带噪声的纵荡速度、横荡速度和艏摇角速度（3 维）。

**部署时，Actor 外面套一层监督包装层**，它在中位数 8% 的控制步中介入，其余时间保持 Actor 的闭环控制：

- **盲漂移重锚定。** 连续 300 步内没有任何波束在 19 m 内看到水华边界：包装层指令向最近的水华图网格航行。
- **偏移环绕重锚定。** 荧光仪几乎没有水华接触，而扫描中水华始终可见、平均距离超过 11 m：包装层指令一次朝向边界的修正航行。
- **斑块递进。** 长任务中，包装层在当前斑块上用完固定的时间预算后，让无人艇前往下一个斑块。

## 训练流程

<img src="assets/pipeline.png" alt="BloomDreamer 训练流程：数据采集、世界模型、策略训练、验收测试" width="100%">

**论文图 S3。** 一个世代的训练流程。

1. **采集。** 特权专家驾驶的 24 个 2,400 步回合，加上当前冠军策略的 8 个回合（含失败回合），都在本地仿真器中产生。
2. **训练世界模型。** 动力学 RSSM 训练 150 轮（随后冻结），环境 RSSM 以 KL 平衡目标训练 150 轮（批大小 16，序列长度 32）。
3. **训练策略。** 行为克隆热启动 5,000 轮，随后是多轮想象训练：每轮先对世界模型和奖励模型微调 100 次迭代，再对 Actor 和 Critic 训练 2,000 次迭代，行为克隆锚权重 0.7。
4. **验收。** 跑 4 到 6 个闭环任务，按路径、圈数、回报和凸包围合度评判；未通过的候选进入单变量诊断，通过的成为下一世代的冠军。

部署的冠军策略 `champB` 是从前一代冠军出发、以锚权重 0.7 连续续训十轮得到的。项目全部训练运行的 130 条命令按时间顺序列在 [`TRAINING_COMMANDS.md`](./TRAINING_COMMANDS.md) 中。

## 仿真环境

<img src="assets/fields.png" alt="理想化训练场与含背景浓度的真实感场" width="100%">

**论文图 S1。** 左：理想化训练场；右：背景浓度 0.12、带大尺度和平滑斑点变化的真实感场。红线为暴发阈值（c = 0.5）。

- **湖泊。** 法国洛林地区马迪讷湖（48.917° N, 5.7495° E），一座 11 km² 的饮用水水库。岸线取自 OpenStreetMap，陆地高程取自哥白尼数字高程模型（Copernicus DEM），二者都落在 512 × 512、单元 12.56 m（边长 6,429 m）的同一局部米制坐标网格上。
- **艇。** VRX 3.1 的 WAM-V 16 无人艇（双体、双推进器），在 Gazebo Harmonic 中以 12 Hz 控制。
- **水华场。** 二维平流–扩散场，带风生、顺岸的环流（峰值 0.05 m s⁻¹），湍流扩散系数 0.5 m² s⁻¹，零通量边界保持水华总量守恒。每次重置随机布置 2 到 6 个半径 10 到 22 m 的不规则斑块。
- **真实感变体。** 背景浓度 0.12，并叠加大尺度和平滑斑点变化，降低边界信号的对比度。
- **运行时不使用特权信息。** 虚拟激光雷达对仿真浓度场做射线投射，只返回距离；真值场只用于训练奖励和任务验证。

## 结果

所有数值均为仿真器中闭环任务的均值 ± 标准差。**围合度**是轨迹质心 90 m 范围内、落在轨迹凸包内的水华网格占全部水华网格的比例；围合度不低于 50% 的任务记为**成功**，没有接触到水华的任务计为 0%。

### 基线比较

| 策略（2,400 步任务） | 每步回报 | 围合度 | 成功任务 |
| :--- | ---: | ---: | ---: |
| 随机策略 | −29.6 ± 14.3 | 2.4 ± 2.2% | 0 / 3 |
| SAC（无模型强化学习） | −211.7 ± 329.7 | 0% | 0 / 10 |
| 特权专家（查询真值浓度梯度） | −9.1 ± 4.9 | 69.3 ± 13.6% | 17 / 20 |
| gen17d，前一代冠军，仅 Actor | −28.9 ± 2.4 | 47.5 ± 40.2% | 19 / 40 |
| champB，仅 Actor | −11.4 ± 8.2 | 60.6 ± 30.5% | 14 / 20 |
| **champB + 部署包装层** | −10.0 ± 9.3 | **68.0 ± 26.8%** | **16 / 20** |
| champJ，仅 Actor（独立随机种子） | −11.7 ± 8.5 | 64.3 ± 30.8% | 16 / 20 |
| **champJ + 部署包装层** | −9.5 ± 9.0 | **67.3 ± 26.3%** | **17 / 20** |

*论文表 2。* 在所测试的配置下，无模型的 SAC 基线没有学会围圈。部署系统在不查询真值浓度梯度的条件下接近了专家：两个种子合并后差值为 −1.6 个百分点（95% 置信区间 −12.0 到 +8.4），二者在 ±15 个百分点的裕度内统计等价。

<img src="assets/fig2_baselines.png" alt="随机策略、专家、部署系统和两个消融配置在真值水华场上的轨迹" width="100%">

**论文图 2。** 叠加在真值水华场上的轨迹，虚线为凸包，点线为 90 m 评分窗口。(a) 随机策略。(b) 特权专家。(c) 部署系统，champB + 包装层。(d, e) 单奖励头的消融：智能体绕真实斑块转（92%），或绕空水面转圈却照样拿到奖励（0%）。(f) 带五头奖励集成的完整方案。

### 更长的任务

| 配置 | 围合度 | 成功任务 |
| :--- | ---: | ---: |
| 系统，2,400 步，无递进 | 68.0 ± 26.8% | 16 / 20 |
| 系统，4,800 步，斑块递进 | 70.5 ± 20.2% | 18 / 20 |
| 系统，4,800 步，递进 + 三策略集成 | **74.4 ± 20.6%** | **19 / 20（95%）** |
| 专家，2,400 步 | 69.3 ± 13.6% | 17 / 20 |
| 专家，4,800 步 | 64.2 ± 20.7% | 18 / 20（90%） |

*论文表 3。* 任务长度加倍后，专家只是反复绕同一个斑块（平均 7.9 圈），而斑块递进让学习系统把多出的时间用到相邻斑块上；再对三个独立训练的策略取动作平均，增益进一步提高。

### 轨迹级验证

<img src="assets/fig5_verification.png" alt="部署系统的六次任务叠加在真值水华场上，其中包含失败任务" width="100%">

**论文图 5。** 部署系统的六次任务与真值水华分布的对比：两次高质量围圈（95% 和 88%），一次典型成功（89%），一次多斑块残余失败（38%），两次偏移环绕失败（0% 和 8%）。所有任务都保留在统计中，包括失败任务。同样的分析此前揭露过一个策略：它完成了 22.5 圈、每圈旋转比为 1.0，却围住了 0% 的水华，任何标量指标都没能发现这一点。

### 适应真实感场

<p align="center"><img src="assets/fig4_domain_adapt.png" alt="域适应：真实感场、原始 Actor 的漂移失败、偶然成功、部署包装层的挽救" width="58%"></p>

**论文图 4。** 在真实感场上，原始 Actor（`realS`，在 24 个真实感场示范上重训练）有 12 / 20 次任务没有接触到水华而漂走：围合度 19.1 ± 32.3%，成功 5 / 20。加上部署包装层后，扫描门控的重锚定挽救了任务：围合度 58.1 ± 31.2%，成功 13 / 20，且没有一次任务不接触水华。

<p align="center"><img src="assets/demo_realistic.gif" alt="动画：在真实感场上重训练的策略在背景浓度下围圈水华斑块" width="64%"></p>

<p align="center"><i>动画：支撑材料视频 S5，真实感场上一次围合度为 85% 的任务。</i></p>

### 设计经验

<p align="center"><img src="assets/fig3_design.png" alt="稀疏与稠密的围圈奖励，以及航向通道对自旋的影响" width="90%"></p>

**论文图 3。** (a) 每圈一次的奖励约每 700 步才出现一次，在 15 步的想象窗口内不可见；每步的角进度奖励则出现在每个窗口中。(b) 没有航向通道时，近似旋转不变的扫描让智能体原地打转，每圈艇体自转 26 次；加入航向通道后降到 1.4 次。

- **稠密的进度奖励。** 在第 14 代引入，带来了项目中最大的行为改进：每回合绕行圈数从 0–1 圈升到 2.5–4.8 圈。
- **航向通道。** 让朝向可观测，消除了偏航惩罚无法解决的自旋病态。
- **奖励集成。** 五个带物理截断的奖励头抑制了单奖励头约在一半任务中陷入的退化解（图 2d, e）。
- **续训而非重训。** 用新奖励从头训练丢掉了贴边跟踪技能；从冠军续训则保留了它（图 S6）。
- **锚是稳定器。** 去掉行为克隆锚后平均围合度几乎不变，但策略不再稳定：10 次任务中有 4 次没有接触水华而漂走。

<table>
  <tr>
    <td width="50%" align="center"><img src="assets/figS5_world_model.png" alt="15 步想象视界上的世界模型预测误差" width="100%"></td>
    <td width="50%" align="center"><img src="assets/figS6_continuation.png" alt="从头训练与冠军续训的对比" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>图 S5。</b>15 步想象视界上的世界模型精度（50 个留出的种子状态）：扫描 MSE 0.089–0.092，速度 MSE 0.325–0.339。</td>
    <td align="center"><b>图 S6。</b>从头训练（gen11）与冠军续训（gen12）的对比：每回合圈数、每步回报和路径长度。</td>
  </tr>
</table>

### 多斑块巡逻

<p align="center"><img src="assets/demo_patrol.gif" alt="动画：分层巡逻控制器在一次任务中逐个围圈四个水华斑块" width="64%"></p>

<p align="center"><img src="assets/figS7_patrol.png" alt="一次四斑块巡逻任务的轨迹、访问顺序和任务时间分配" width="64%"></p>

<p align="center"><i>动画：支撑材料视频 S6，四斑块巡逻任务。<b>论文图 S7：</b>同一次任务的访问顺序和任务时间分配。</i></p>

分层巡逻控制器把负责局部围圈的学习 Actor 与负责斑块间转移的脚本状态机结合起来：先绕当前斑块 600 步，再前往最近的未访问斑块。在四次 3,600 步的演示任务中，无人艇访问并围圈了最多四个斑块，转移距离 50 到 250 m（**图 S7**；动画为支撑材料视频 S6）。

### 抗扰动能力

把风生流速从训练值提高三倍（0.05 到 0.15 m s⁻¹）后，不带包装层的冠军 Actor 仍保持 55.6 ± 32.7% 的围合度和 7 / 10 的成功任务；静水条件下为 60.6 ± 30.5% 和 14 / 20。

## 开始使用

代码按实际使用时的原样发布。启动脚本里仍保留作者机器上的绝对路径，需要按你的环境修改；下面的命令与原命令相同，只是把路径做了泛化。每一步的详细说明见 [DOCUMENTATION.md](./DOCUMENTATION.md)（英文）。

### 环境要求

| 组件 | 作者使用的版本 |
| :--- | :--- |
| 操作系统 | Ubuntu 24.04（也在 Windows 11 的 WSL2 中使用） |
| ROS 2 | Jazzy，`ros_gz` 随 VRX 的依赖列表安装 |
| Gazebo | Gazebo Sim 8.14.0（Harmonic） |
| VRX | `osrf/vrx`，分支 `jazzy`，提交 `7609d1b`，外加一个一行的补丁 |
| Python | 3.12，PyTorch 2.10（CUDA 版），NumPy 1.26，SciPy 1.11 |
| GPU | 一块 NVIDIA GPU，用于训练和运行策略 |

### 安装

```bash
# 0) 克隆本仓库，放在 ROS 2 工作空间之外的任意位置
git clone https://github.com/mutianwei521/BloomDreamer.git ~/BloomDreamer
R=~/BloomDreamer

# 1) ROS 2 Jazzy 与 Gazebo Harmonic：https://docs.ros.org/en/jazzy/Installation.html
sudo apt install python3-colcon-common-extensions python3-rosdep
mkdir -p ~/usv_ws/src && cd ~/usv_ws/src
git clone -b jazzy https://github.com/osrf/vrx.git
git -C vrx checkout 7609d1b

# 2) 对 VRX 的唯一一处修改、三个 ROS 2 功能包、湖体模型
git -C vrx apply $R/gazebo/vrx/vrx_changes.patch
cp -r $R/ros2_ws/src/bloom_interfaces $R/ros2_ws/src/bloom_field $R/ros2_ws/src/bloom_env .
bash $R/setup/install_madine_models.sh vrx/vrx_gz $R/gazebo
cp $R/gazebo/config/madine_spawn.yaml ~/usv_ws/

# 3) 编译，然后安装 Python 包
cd ~/usv_ws && sudo rosdep init && rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
python3 -m pip install --break-system-packages -r $R/requirements.txt
```

### 快速上手

```bash
# 建一个包含全部 Python 程序的扁平目录（它们以普通模块的方式互相导入）
bash $R/setup/make_rundir.sh $R ~/dual_rssm_data && cd ~/dual_rssm_data

# 1) 在专家示范上训练世界模型：先动力学 RSSM，再环境 RSSM
python3 train_dual_rssm.py --data datasetT.npz --epochs 150 --batch 16 --seq-len 32 --out wm12

# 2) 策略：BC 热启动，再进行十轮 BC 锚定的想象训练（冠军方案）
python3 dreamer_server.py --ckpt wm12/dual_rssm.pt --data datasetT.npz --warm gen17d_best.pt \
    --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 \
    --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 \
    --seed 602 --out champB

# 3) 在仿真器中执行任务（先按 DOCUMENTATION.md 第 4.2 节启动仿真器）
python3 log_episodes.py --ckpt champB.pt --world-ckpt patches_wm12.pt --episodes 20 --steps 2400 \
    --front-finder generic --d-mode nearest --w-pen 0.5 --obs-heading --circ-bonus 2.0 \
    --u-floor 0.5 --d-scale 2.5 --snap-x 300 --snap-y 170 --device cuda --out stat20_champB.npz
python3 eval_hier.py --ckpt champB.pt --world-ckpt patches_wm12.pt --episodes 20 --steps 2400 \
    --wrap-steps 0 --out stat_hier.npz          # 同一个 Actor，外面套部署包装层

# 4) 围合度：轨迹凸包与真值水华场比对
python3 analyze_hier.py stat_hier.npz
```

这些命令中提到的数据集和检查点（`datasetT.npz`、`gen17d_best.pt`、`champB.pt`、`patches_wm12.pt`）不包含在仓库中，见[检查点与数据](#检查点与数据)。

## 仓库结构

```
BloomDreamer/
├── ros2_ws/src/
│   ├── bloom_interfaces/     水华场的服务定义（query、scan）
│   ├── bloom_field/          动态水华场节点、虚拟激光雷达、荧光仪、单元测试
│   ├── bloom_env/            Gym 风格环境：观测、动作、奖励、课程；数据采集
│   └── dual_rssm/            Dual-RSSM 世界模型、想象训练、任务驱动程序
├── gazebo/                   马迪讷湖世界与模型、VRX 补丁与版本、出生点位姿
├── madine/, terrain/         岸线与高程数据；湖底地形的构建
├── training/                 SAC 基线
├── evaluation/               部署包装层、策略集成、专家 / 随机 / SAC / 巡逻评测程序
├── analysis/                 围合度指标、统计检验、论文表格与诊断
├── figures/, rendering/      绘制论文图表和渲染视频的脚本
├── scripts/                  全部启动脚本，按实验类型分组
├── setup/                    安装辅助脚本
├── assets/                   本 README 使用的图片和动画
├── DOCUMENTATION.md          完整文档（英文）：内容、安装、使用、论文到代码的对照
├── TRAINING_COMMANDS.md      每次训练运行的命令行
└── MANIFEST.tsv              每个文件的大小、SHA-256 和一句话说明
```

| 你想…… | 从这里开始 |
| :--- | :--- |
| 不开仿真器运行水华场 | `ros2_ws/src/bloom_field/test/test_field.py`，`scripts/stack_checks/run_field_test.sh` |
| 采集示范数据 | `ros2_ws/src/bloom_env/bloom_env/collect_dataset.py`，`scripts/data_collection/` |
| 训练世界模型 | `ros2_ws/src/dual_rssm/train_dual_rssm.py` |
| 训练策略 | `ros2_ws/src/dual_rssm/dreamer_server.py`（离线，BC 锚定）、`imagine.py`（单独的想象训练步）、`dreamer_online.py`（在线变体） |
| 执行任务 | `ros2_ws/src/dual_rssm/log_episodes.py`（仅 Actor）、`evaluation/eval_hier.py`（Actor + 包装层）、`evaluation/eval_hier_ens2.py`（策略集成） |
| 运行基线 | `evaluation/log_expert_snap.py`、`evaluation/random_snap.py`、`evaluation/eval_sac.py`、`training/sac_baseline.py` |
| 计算围合度和统计量 | `analysis/analyze_hier.py`、`analysis/stats_tests.py`、`analysis/verify_31_numbers.py` |
| 把论文中的表格追溯到对应的运行 | `DOCUMENTATION.md` 第 5 节，`TRAINING_COMMANDS.md` |

## 检查点与数据

训练好的检查点、回合计数据集和任务日志不包含在本仓库中，它们的可用性在论文的数据可用性声明中说明。脚本按项目中的名字调用它们（`champB.pt`、`champJ.pt`、`patches_wm12.pt`、`datasetT.npz` 等），[DOCUMENTATION.md](./DOCUMENTATION.md) 第 8 节列出了这些名字。没有这些文件时，`train_dual_rssm.py` 和 `dreamer_server.py` 训练出的检查点就是评测程序所加载的格式。

## 引用

如果这项工作对你有帮助，请引用论文：

```bibtex
@misc{mu2026bloomdreamer,
  title        = {Autonomous Cyanobacterial Bloom Encirclement by World-Model
                  Reinforcement Learning on an Unmanned Surface Vehicle},
  author       = {Mu, Tianwei and Shen, Bolin and Wang, Wenhong and Liu, Jihai and
                  Luo, Qing and Xiao, Min and Li, Jun and Yang, Hui and
                  Yuan, Mingzhe and Huang, Manhong},
  year         = {2026},
  howpublished = {Manuscript submitted for publication},
  note         = {Code: \url{https://github.com/mutianwei521/BloomDreamer}}
}
```

## 致谢

仿真建立在 RobotX 社区和开源机器人基金会（OSRF）的 [VRX（Virtual RobotX）](https://github.com/osrf/vrx)、[ROS 2](https://www.ros.org/) 和 [Gazebo Sim](https://gazebosim.org/) 之上。世界模型沿用 Richard 等人的 Dual-RSSM（*Learning Behaviors through Physics-driven Latent Imagination*，CoRL 2021）；Actor–Critic 训练使用了 DreamerV3（Hafner 等）中的技术；无模型基线为 Soft Actor-Critic（Haarnoja 等）。岸线数据 © OpenStreetMap 贡献者（ODbL）；高程数据来自 Copernicus DEM，© 欧盟与 ESA，2021。

## 许可证

作者编写的代码以 [MIT 许可证](./LICENSE)发布，版权所有 © 2026 BloomDreamer 作者。

三个 ROS 2 功能包（`bloom_interfaces`、`bloom_field`、`bloom_env`；`package.xml`、`setup.py`）的元数据声明为 Apache-2.0。第三方组件保留各自的许可证：VRX（Apache-2.0）；OpenStreetMap 岸线数据（ODbL）；Copernicus DEM（© 欧盟与 ESA，2021）。
