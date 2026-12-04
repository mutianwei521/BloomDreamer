<div align="center">

# BloomDreamer

**Autonomous Cyanobacterial Bloom Encirclement<br>by World-Model Reinforcement Learning on an Unmanned Surface Vehicle**

Tianwei Mu<sup>1,2</sup>, Bolin Shen<sup>1</sup>, Wenhong Wang<sup>2</sup>, Jihai Liu<sup>2</sup>, Qing Luo<sup>3</sup>, Min Xiao<sup>3</sup>, Jun Li<sup>1</sup>, Hui Yang<sup>1</sup>, Mingzhe Yuan<sup>2,4</sup>, Manhong Huang<sup>5</sup>

<sup>1</sup>Shenyang Jianzhu University&nbsp;&nbsp;&nbsp;<sup>2</sup>Guangzhou Institute of Industrial Intelligence&nbsp;&nbsp;&nbsp;<sup>3</sup>Shenyang University&nbsp;&nbsp;&nbsp;<sup>4</sup>Shenyang Institute of Automation, Chinese Academy of Sciences&nbsp;&nbsp;&nbsp;<sup>5</sup>Donghua University

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE) [![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-2C5AA0?logo=ros&logoColor=white)](https://docs.ros.org/en/jazzy/) [![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-1B2A3A)](https://gazebosim.org/) [![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Platform](https://img.shields.io/badge/Platform-Ubuntu%2024.04%20%7C%20WSL2-4C8C2B)](https://ubuntu.com/desktop/wsl) [![Vehicle](https://img.shields.io/badge/Vehicle-WAM--V%2016%20(VRX)-1F6F8B)](https://github.com/osrf/vrx)

[**English**](./README.md) &nbsp;|&nbsp; [**简体中文**](./README_zh.md) &nbsp;|&nbsp; [Documentation](./DOCUMENTATION.md) &nbsp;|&nbsp; [Training commands](./TRAINING_COMMANDS.md) &nbsp;|&nbsp; [Citation](#citation)

*Research Article submitted to Environmental Science & Technology*

</div>

<img src="assets/demo_hero.gif" alt="Animation: a learned policy circles a bloom patch on the realistic field of the simulated lake" width="100%">

<p align="center"><b>A learned policy encircles a cyanobacterial bloom patch.</b> Top-down view of one 2,400-step mission on the realistic field in the Lake Madine simulation: the USV (▲) starts at a bloom patch (★ spawn point) and circles it along its boundary until the end of the mission, with a positive cumulative return (Video S4 of the Supporting Information). Red dashed line: bloom contour; white wake: the last 90 control steps.</p>

## Overview

BloomDreamer is a world-model reinforcement learning framework that lets an unmanned surface vehicle (USV) **find, approach and encircle cyanobacterial bloom patches on its own**, from onboard sensing alone. Encircling turns a bloom boundary into quantitative extent (area, perimeter, drift), which fixed transects and reactive gradient following do not provide. The policy never sees the concentration field: it perceives the bloom through a 541-beam virtual lidar, a fluorometer reading, its body velocity and its heading.

The framework was developed and evaluated in a Gazebo Harmonic simulation of Lake Madine (France) with the WAM-V 16 USV of the Virtual RobotX (VRX) framework. This repository holds everything that produced the results of the paper: the simulation environment, the world model and policy training, the deployment wrapper, the evaluation drivers and the trajectory-level verification.

- **Decoupled world model.** Two recurrent state-space models (Dual-RSSM) separate *platform dynamics* from *bloom perception* and compress the 547-dimensional observation into a 60-dimensional latent state. The Dynamics RSSM is pretrained and then frozen; the Environment RSSM is fine-tuned when the field changes.
- **Imagination instead of trial and error.** Actor and critic are trained on 15-step rollouts of the world model. A dense angular-progress reward makes encirclement visible inside this short horizon, and a behavior-cloning anchor keeps the policy stable while it is refined.
- **Supervision at deployment.** A wrapper that reads only the onboard scan, the fluorometer and the vehicle pose detects drift and re-anchors the vessel, and guides it from patch to patch in long missions.
- **Independent verification.** The convex hull of every trajectory is compared with the ground-truth bloom field. This *containment* metric exposes reward hacking that lap counts and returns miss.
- **Results.** 68.0 % containment in 2,400-step missions, on par with the privileged gradient-following expert (69.3 %); **74.4 % containment and 95 % mission success** in 4,800-step missions with patch progression and a three-policy ensemble (expert: 64.2 % and 90 %); on a realistic field with background concentration, re-anchoring raises containment from 19.1 % to 58.1 %.

## Framework

<p align="center"><img src="assets/fig1_framework.png" alt="BloomDreamer framework: sense, model, act, dream" width="64%"></p>

**Figure 1 of the paper.** (a) **Sense.** A USV encircles a bloom in the Lake Madine simulation with a 270° virtual lidar of 20 m range, boundary distance, heading and velocity. (b) **Model.** A Dual-RSSM world model fuses both streams into one latent state. (c) **Act.** The actor turns this state into left and right thrust; a deployment wrapper re-anchors the boat in about 8 % of the steps. (d) **Dream.** Actor and critic are trained in imagination on 15-step rollouts of the world model, with imagined rewards, λ-returns and a behavior-cloning anchor.

| Module | What it sees | Role | Size |
| :--- | :--- | :--- | :--- |
| Dynamics RSSM | previous latent, thruster action; posterior also the body velocity | how the boat moves; pretrained 150 epochs, then frozen | 200-d GRU state + 30-d stochastic latent |
| Environment RSSM | previous latent, body velocity; posterior also the 544-d perceptual stream | what surrounds the boat; KL-balanced fine-tuning | 200-d GRU state + 30-d stochastic latent |
| Actor | 60-d joint latent | left and right thrust in [−1, 1], tanh-squashed Gaussian policy | 60 → 200 → 200 → 2 |
| Critic | 60-d joint latent | value with two-hot discretization and an EMA target network | 60 → 200 → 200 → 255 |
| Reward ensemble | 60-d joint latent | five heads, averaged and clamped to the physical range | 5 × (60 → 200 → 200 → 255) |

**Observation (547 dimensions).** 541 lidar ranges over a 270° forward fan with 0.5° spacing (first crossing of the bloom threshold, normalized by 20 m), signed distance to the bloom boundary from the lidar and the fluorometer (1), heading as (sin ψ, cos ψ) (2), and noisy surge, sway and yaw rate (3).

**At deployment the actor is wrapped in a supervisory layer** that intervenes in a median of 8 % of the control steps and leaves closed-loop control to the actor at all other times:

- **Blind-drift re-anchoring.** No beam sees a bloom boundary within 19 m for 300 consecutive steps: the wrapper commands a transit toward the nearest mapped bloom cell.
- **Offset-orbit re-anchoring.** The fluorometer registers little bloom contact while the bloom stays visible in the scan at more than 11 m: the wrapper commands one corrective transit toward the boundary.
- **Patch progression.** In long missions the wrapper moves the USV on to the next patch after a fixed time budget on the current one.

## Training pipeline

<img src="assets/pipeline.png" alt="Training pipeline of BloomDreamer: data collection, world model, policy training, acceptance test" width="100%">

**Figure S3 of the paper.** One generation of the pipeline.

1. **Collect.** 24 episodes of 2,400 steps driven by the privileged expert, plus 8 rollouts of the current champion including its failures, on the local simulator.
2. **Train the world model.** Dynamics RSSM for 150 epochs (then frozen), Environment RSSM for 150 epochs with a KL-balanced objective (batch 16, sequence length 32).
3. **Train the policy.** Behavior-cloning warm start for 5,000 epochs, then rounds of imagination: 100 iterations of world-model and reward fine-tuning followed by 2,000 iterations for actor and critic, with a behavior-cloning anchor of 0.7.
4. **Accept.** 4 to 6 closed-loop missions are judged by path, laps, return and convex-hull containment; a failed candidate goes into single-variable diagnosis, a passed one becomes the champion of the next generation.

The deployed champion `champB` is the result of ten such rounds continued from the previous champion with anchor 0.7. All training runs of the project, 130 commands in chronological order, are listed in [`TRAINING_COMMANDS.md`](./TRAINING_COMMANDS.md).

## Simulation environment

<img src="assets/fields.png" alt="Idealized training field and realistic field with background concentration" width="100%">

**Figure S1 of the paper.** The idealized training field (left) and the realistic field with a background concentration of 0.12 and smooth and speckle variation (right); red line: outbreak threshold (c = 0.5).

- **Lake.** Lake Madine, Lorraine, France (48.917° N, 5.7495° E), an 11 km² drinking-water reservoir. Shoreline from OpenStreetMap, land elevation from the Copernicus DEM, both on a 512 × 512 grid of 12.56 m cells (6,429 m on a side) in one local metric frame.
- **Vehicle.** The WAM-V 16 USV (twin hull, two thrusters) of VRX 3.1 in Gazebo Harmonic, controlled at 12 Hz.
- **Bloom field.** A 2-D advection–diffusion field with a wind-driven, shore-following gyre (peak 0.05 m s⁻¹) and turbulent diffusivity of 0.5 m² s⁻¹, with zero-flux boundaries that preserve the bloom mass. Every reset places 2 to 6 irregular patches of 10 to 22 m radius.
- **Realistic variant.** A background concentration of 0.12 with large-scale and speckle variation lowers the contrast of the boundary signal.
- **No privileged input at run time.** The virtual lidar ray-casts the simulated concentration field and returns ranges only; the true field is used for the training reward and for the verification of the missions.

## Results

All numbers are mean ± SD over closed-loop missions in the simulator. **Containment** is the share of the bloom cells within 90 m of the trajectory centroid that lie inside the convex hull of the trajectory; a mission **succeeds** when its containment is at least 50 %, and a mission without bloom contact counts as 0 %.

### Baseline comparison

| Policy (2,400-step missions) | Return per step | Containment | Successful missions |
| :--- | ---: | ---: | ---: |
| Random | −29.6 ± 14.3 | 2.4  ± 2.2 % | 0 / 3 |
| SAC (model-free RL) | −211.7 ± 329.7 | 0 % | 0 / 10 |
| Privileged expert (queries the true concentration gradient) | −9.1 ± 4.9 | 69.3  ± 13.6 % | 17 / 20 |
| gen17d, earlier champion, actor only | −28.9 ± 2.4 | 47.5  ± 40.2 % | 19 / 40 |
| champB, actor only | −11.4 ± 8.2 | 60.6  ± 30.5 % | 14 / 20 |
| **champB + deployment wrapper** | −10.0 ± 9.3 | **68.0  ± 26.8 %** | **16 / 20** |
| champJ, actor only (independent seed) | −11.7 ± 8.5 | 64.3  ± 30.8 % | 16 / 20 |
| **champJ + deployment wrapper** | −9.5 ± 9.0 | **67.3  ± 26.3 %** | **17 / 20** |

*Table 2 of the paper.* The model-free SAC baseline does not learn to encircle under the tested configuration. The deployed system approaches the expert, which is allowed to query the true concentration gradient, without that information: pooled over both seeds the difference is −1.6 percentage points (95 % CI −12.0 to +8.4), and the two are statistically equivalent within ±15 points.

<img src="assets/fig2_baselines.png" alt="Trajectories of the random policy, the expert, the deployed system and two ablation arms on the true bloom field" width="100%">

**Figure 2 of the paper.** Trajectories on the ground-truth bloom fields with convex hulls (dashed) and the 90 m scoring window (dotted). (a) Random policy. (b) Privileged expert. (c) Deployed system, champB + wrapper. (d, e) Ablation with a single reward head: the agent orbits a real patch (92 %) or circles empty water and still collects reward (0 %). (f) Full recipe with the five-head ensemble.

### Longer missions

| Configuration | Containment | Successful missions |
| :--- | ---: | ---: |
| System, 2,400 steps, no progression | 68.0  ± 26.8 % | 16 / 20 |
| System, 4,800 steps, patch progression | 70.5  ± 20.2 % | 18 / 20 |
| System, 4,800 steps, progression + three-policy ensemble | **74.4  ± 20.6 %** | **19 / 20 (95 %)** |
| Expert, 2,400 steps | 69.3  ± 13.6 % | 17 / 20 |
| Expert, 4,800 steps | 64.2  ± 20.7 % | 18 / 20 (90 %) |

*Table 3 of the paper.* With twice the mission length the expert repeats the same patch (7.9 laps on average), whereas patch progression lets the learned system spend the extra time on neighbouring patches; averaging the actions of three independently trained policies adds a further gain.

### Trajectory-level verification

<img src="assets/fig5_verification.png" alt="Six missions of the deployed system overlaid on the true bloom field, including failures" width="100%">

**Figure 5 of the paper.** Six missions of the deployed system against the ground-truth bloom distribution: two high-quality encirclements (95 % and 88 %), a typical success (89 %), a multi-patch residual failure (38 %) and two offset-orbit failures (0 % and 8 %). All missions are kept in the statistics, including the failures. The same analysis earlier exposed a policy that completed 22.5 laps with a rotation-per-lap ratio of 1.0 and enclosed 0 % of the bloom, which no scalar metric revealed.

### Adaptation to a realistic field

<p align="center"><img src="assets/fig4_domain_adapt.png" alt="Domain adaptation: realistic field, drift failure of the raw actor, occasional success, rescue by the deployment wrapper" width="58%"></p>

**Figure 4 of the paper.** On the realistic field the raw actor (`realS`, retrained on 24 realistic-field demonstrations) drifts without bloom contact in 12 of 20 missions: 19.1  ± 32.3 % containment and 5 / 20 successes. With the deployment wrapper, scan-gated re-anchoring rescues the missions: 58.1  ± 31.2 % containment, 13 / 20 successes and no mission without bloom contact.

<p align="center"><img src="assets/demo_realistic.gif" alt="Animation: a policy retrained on a realistic field encircles a bloom patch despite background concentration" width="64%"></p>

<p align="center"><i>Animation: Video S5 of the Supporting Information, a mission on the realistic field with 85 % containment.</i></p>

### Design lessons

<p align="center"><img src="assets/fig3_design.png" alt="Sparse versus dense closure reward, and the effect of heading channels on self-rotation" width="90%"></p>

**Figure 3 of the paper.** (a) A per-lap bonus arrives about once every 700 steps and is invisible in a 15-step imagination window; a per-step angular-progress reward is present in every window. (b) Without heading channels the nearly rotation-invariant scan lets the agent spin in place, 26 hull rotations per lap; with heading channels the ratio drops to 1.4.

- **Dense progress reward.** Introduced in generation 14, it produced the largest behavioural gain of the project: orbit laps rose from 0–1 to 2.5–4.8 per episode.
- **Heading channels.** Making orientation observable removed a self-rotation pathology that yaw penalties could not fix.
- **Reward ensemble.** Five heads with physical clamping suppress a degenerate solution that a single head falls into in about half of the missions (Figure 2d, e).
- **Continue, do not retrain.** From-scratch training with a new reward lost the boundary-tracking skill; continuation from the champion kept it (Figure S6).
- **Anchor as a stabilizer.** Removing the behavior-cloning anchor leaves the mean containment nearly unchanged but makes the policy unstable: 4 of 10 missions drift without bloom contact.

<table>
  <tr>
    <td width="50%" align="center"><img src="assets/figS5_world_model.png" alt="World-model prediction error over the 15-step imagination horizon" width="100%"></td>
    <td width="50%" align="center"><img src="assets/figS6_continuation.png" alt="From-scratch training versus champion continuation" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>Figure S5.</b> World-model accuracy over the 15-step imagination horizon (50 held-out seed states): scan MSE 0.089–0.092, velocity MSE 0.325–0.339.</td>
    <td align="center"><b>Figure S6.</b> From-scratch training (gen11) versus continuation of the champion (gen12): laps per episode, return per step and path length.</td>
  </tr>
</table>

### Multi-patch patrol

<p align="center"><img src="assets/demo_patrol.gif" alt="Animation: hierarchical patrol controller visiting and encircling four bloom patches in one mission" width="64%"></p>

<p align="center"><img src="assets/figS7_patrol.png" alt="Trajectory of a four-patch patrol mission with visit order and mission time allocation" width="64%"></p>

<p align="center"><i>Animation: Video S6 of the Supporting Information, the four-patch patrol mission. <b>Figure S7 of the paper:</b> the same mission with its visit order and mission time allocation.</i></p>

A hierarchical patrol controller combines the learned actor for local encirclement with a scripted state machine for patch-to-patch transitions: it circles the current patch for 600 steps and then transits to the nearest unvisited patch. In four demonstration missions of 3,600 steps the USV visited and encircled up to four patches with transits of 50 to 250 m (**Figure S7**; animation: Video S6 of the Supporting Information).

### Disturbance robustness

With the wind-driven current raised threefold from the training value (0.05 to 0.15 m s⁻¹), the champion actor without the wrapper kept 55.6  ± 32.7 % containment and 7 / 10 successful missions, against 60.6  ± 30.5 % and 14 / 20 in calm water.

## Getting started

The code is released as it was used. The launch scripts still carry the absolute paths of the authors' machines and are meant to be adapted; the commands below are the same commands with the paths generalized. [DOCUMENTATION.md](./DOCUMENTATION.md) describes every step in detail.

### Requirements

| Component | Version used by the authors |
| :--- | :--- |
| Operating system | Ubuntu 24.04 (also used inside WSL2 on Windows 11) |
| ROS 2 | Jazzy, with `ros_gz` from the VRX dependency list |
| Gazebo | Gazebo Sim 8.14.0 (Harmonic) |
| VRX | `osrf/vrx`, branch `jazzy`, commit `7609d1b`, plus one one-line patch |
| Python | 3.12 with PyTorch 2.10 (CUDA build), NumPy 1.26, SciPy 1.11 |
| GPU | one NVIDIA GPU, for training and for running the policies |

### Installation

```bash
# 0) this repository, anywhere outside the ROS 2 workspace
git clone https://github.com/mutianwei521/BloomDreamer.git ~/BloomDreamer
R=~/BloomDreamer

# 1) ROS 2 Jazzy and Gazebo Harmonic: https://docs.ros.org/en/jazzy/Installation.html
sudo apt install python3-colcon-common-extensions python3-rosdep
mkdir -p ~/usv_ws/src && cd ~/usv_ws/src
git clone -b jazzy https://github.com/osrf/vrx.git
git -C vrx checkout 7609d1b

# 2) the one change to VRX, the three ROS 2 packages, the lake models
git -C vrx apply $R/gazebo/vrx/vrx_changes.patch
cp -r $R/ros2_ws/src/bloom_interfaces $R/ros2_ws/src/bloom_field $R/ros2_ws/src/bloom_env .
bash $R/setup/install_madine_models.sh vrx/vrx_gz $R/gazebo
cp $R/gazebo/config/madine_spawn.yaml ~/usv_ws/

# 3) build, then the Python packages
cd ~/usv_ws && sudo rosdep init && rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
python3 -m pip install --break-system-packages -r $R/requirements.txt
```

### Quick start

```bash
# one flat directory with all Python programs (they import each other as plain modules)
bash $R/setup/make_rundir.sh $R ~/dual_rssm_data && cd ~/dual_rssm_data

# 1) world model on the expert demonstrations: Dynamics RSSM, then Environment RSSM
python3 train_dual_rssm.py --data datasetT.npz --epochs 150 --batch 16 --seq-len 32 --out wm12

# 2) policy: BC warm start, then ten rounds of BC-anchored imagination (champion recipe)
python3 dreamer_server.py --ckpt wm12/dual_rssm.pt --data datasetT.npz --warm gen17d_best.pt \
    --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 \
    --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 \
    --seed 602 --out champB

# 3) missions in the simulator (start the simulator stack first, DOCUMENTATION.md Section 4.2)
python3 log_episodes.py --ckpt champB.pt --world-ckpt patches_wm12.pt --episodes 20 --steps 2400 \
    --front-finder generic --d-mode nearest --w-pen 0.5 --obs-heading --circ-bonus 2.0 \
    --u-floor 0.5 --d-scale 2.5 --snap-x 300 --snap-y 170 --device cuda --out stat20_champB.npz
python3 eval_hier.py --ckpt champB.pt --world-ckpt patches_wm12.pt --episodes 20 --steps 2400 \
    --wrap-steps 0 --out stat_hier.npz          # the same actor inside the deployment wrapper

# 4) containment: trajectory hull against the true bloom field
python3 analyze_hier.py stat_hier.npz
```

The datasets and checkpoints named in these commands (`datasetT.npz`, `gen17d_best.pt`, `champB.pt`, `patches_wm12.pt`) are not part of the repository; see [Checkpoints and data](#checkpoints-and-data).

## Repository structure

```
BloomDreamer/
├── ros2_ws/src/
│   ├── bloom_interfaces/     service definitions of the bloom field (query, scan)
│   ├── bloom_field/          dynamic bloom field node, virtual lidar, fluorometer, unit test
│   ├── bloom_env/            Gym-style environment: observation, action, reward, curriculum; data collection
│   └── dual_rssm/            Dual-RSSM world model, imagination training, mission driver
├── gazebo/                   Lake Madine world and models, VRX patch and revision, spawn pose
├── madine/, terrain/         shoreline and elevation data; build of the lake terrain
├── training/                 SAC baseline
├── evaluation/               deployment wrapper, policy ensemble, expert / random / SAC / patrol drivers
├── analysis/                 containment metric, statistics, tables and diagnostics of the paper
├── figures/, rendering/      scripts that drew the figures and rendered the videos
├── scripts/                  every launch script, grouped by experiment type
├── setup/                    installation helpers
├── assets/                   figures and animations of this README
├── DOCUMENTATION.md          full documentation: contents, installation, use, map from the paper to the code
├── TRAINING_COMMANDS.md      command line of every training run
└── MANIFEST.tsv              every file with size, SHA-256 and a one-line description
```

| You want to … | Start at |
| :--- | :--- |
| run the bloom field without the simulator | `ros2_ws/src/bloom_field/test/test_field.py`, `scripts/stack_checks/run_field_test.sh` |
| collect demonstrations | `ros2_ws/src/bloom_env/bloom_env/collect_dataset.py`, `scripts/data_collection/` |
| train the world model | `ros2_ws/src/dual_rssm/train_dual_rssm.py` |
| train the policy | `ros2_ws/src/dual_rssm/dreamer_server.py` (offline, BC-anchored), `imagine.py` (imagination step alone), `dreamer_online.py` (online variant) |
| run missions | `ros2_ws/src/dual_rssm/log_episodes.py` (actor alone), `evaluation/eval_hier.py` (actor + wrapper), `evaluation/eval_hier_ens2.py` (policy ensemble) |
| run the baselines | `evaluation/log_expert_snap.py`, `evaluation/random_snap.py`, `evaluation/eval_sac.py`, `training/sac_baseline.py` |
| compute containment and statistics | `analysis/analyze_hier.py`, `analysis/stats_tests.py`, `analysis/verify_31_numbers.py` |
| trace a table of the paper to its runs | `DOCUMENTATION.md` Section 5, `TRAINING_COMMANDS.md` |

## Checkpoints and data

Trained checkpoints, episode datasets and mission logs are not part of this repository; their availability is stated in the data availability statement of the paper. The scripts expect them under the names used in the project (`champB.pt`, `champJ.pt`, `patches_wm12.pt`, `datasetT.npz`, …), which [DOCUMENTATION.md](./DOCUMENTATION.md) Section 8 lists. Without them, `train_dual_rssm.py` and `dreamer_server.py` write checkpoints in the format that the evaluation drivers load.

## Citation

If you find this work useful, please cite the paper:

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

## Acknowledgements

The simulation builds on [VRX (Virtual RobotX)](https://github.com/osrf/vrx) by the RobotX community and Open Source Robotics Foundation, on [ROS 2](https://www.ros.org/) and [Gazebo Sim](https://gazebosim.org/). The world model follows the Dual-RSSM of Richard et al. (*Learning Behaviors through Physics-driven Latent Imagination*, CoRL 2021); the actor–critic training uses techniques from DreamerV3 (Hafner et al.), and the model-free baseline is Soft Actor-Critic (Haarnoja et al.). Shoreline data © OpenStreetMap contributors (ODbL); elevation data produced using Copernicus DEM, © European Union and ESA, 2021.

## License

The code written by the authors is released under the [MIT License](./LICENSE); copyright © 2026 the BloomDreamer authors.

The metadata of the three ROS 2 packages (`bloom_interfaces`, `bloom_field`, `bloom_env`; `package.xml`, `setup.py`) declares Apache-2.0. Third-party components keep their own licenses: VRX (Apache-2.0), OpenStreetMap shoreline data (ODbL), Copernicus DEM (© European Union and ESA, 2021).
