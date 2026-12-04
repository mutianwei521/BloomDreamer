> **Note.** This is the README of the archived code release that accompanies the manuscript; it is unchanged apart from this note. File counts and file names describe that archive. This repository additionally holds the overview [`README.md`](./README.md), its Chinese version [`README_zh.md`](./README_zh.md), the figures and animations under `assets/`, `CITATION.cff`, `.gitignore` and `.gitattributes`, and its [`MANIFEST.tsv`](./MANIFEST.tsv) lists the files of this repository.
> In `requirements.txt`, `setup/make_rundir.sh` and `TRAINING_COMMANDS.md`, the references to the former `README.md` name this file.

# BloomDreamer — source code

Code for the Research Article **“Autonomous Cyanobacterial Bloom Encirclement by World-Model Reinforcement Learning on an Unmanned Surface Vehicle”** by Tianwei Mu, Bolin Shen, Wenhong Wang, Jihai Liu, Qing Luo, Min Xiao, Jun Li, Hui Yang, Mingzhe Yuan and Manhong Huang, submitted to *Environmental Science & Technology*.

Version 1.0, 2026-12-04. The archive holds 289 files; `MANIFEST.tsv` lists every file with its SHA-256 hash and a one-line description.

## 1. What the release contains

The release is the code with which the results of the paper were produced. It is released as it was used: the programs are unchanged and the launch scripts still contain the absolute paths of the authors' machines (Section 7 lists them). Checkpoints, datasets and mission logs are not part of the archive (Section 8).

| Part of the work | Folders | Content |
| --- | --- | --- |
| Simulation environment (Section 2.1) | `ros2_ws/src/bloom_field`, `ros2_ws/src/bloom_interfaces`, `ros2_ws/src/bloom_env`; `gazebo/`, `madine/`, `terrain/` | Gazebo Harmonic world of Lac de Madine with the VRX WAM-V; a dynamic bloom concentration field with a virtual lidar and a fluorometer; the Gym-style environment (observation, action, reward, reset); the build of the lake terrain |
| World model and policy training (Sections 2.3 and 2.4) | `ros2_ws/src/dual_rssm`, `training/`, `TRAINING_COMMANDS.md` | Dual-RSSM world model, latent-imagination training, offline continuation with behavior-cloning warm start and anchor, the online variant, the SAC baseline; the command line of every training run |
| Closed-loop evaluation (Section 2.5, Results) | `evaluation/`, `scripts/` | Mission drivers for the actor, the deployment wrapper, the policy ensemble, the privileged expert, the random and SAC baselines and the patrol controller; every launch script |
| Containment analysis and statistics (Sections 2.5 and 3.1) | `analysis/` | Convex-hull containment against the true bloom field, statistical tests, recomputation of the numbers of Section 3.1 from the mission logs |
| Figures and videos | `figures/`, `rendering/`, `scripts/video/` | Scripts that drew the figures and rendered the supplementary videos |

## 2. Requirements

| Component | Version used by the authors |
| --- | --- |
| Operating system | Ubuntu 24.04 (used inside WSL2 on Windows 11) |
| ROS 2 | Jazzy, with `ros_gz` (installed with the dependency list of VRX) |
| Gazebo | Gazebo Sim 8.14.0 (Harmonic) |
| VRX | `https://github.com/osrf/vrx.git`, branch `jazzy`, commit `7609d1b`, plus the one-line change described in Section 3.1 |
| Python | 3.12.3 |
| PyTorch | 2.10.0, CUDA 12.8 build |
| NumPy, SciPy, Matplotlib, Pillow | 1.26.4, 1.11.4, 3.6.3, 10.2.0 |
| GPU | one NVIDIA GPU with CUDA, for training and for running the policies (the scripts pass `--device cuda`) |

## 3. Installation

```bash
# ROS 2 Jazzy and Gazebo Harmonic: https://docs.ros.org/en/jazzy/Installation.html
sudo apt install python3-colcon-common-extensions python3-rosdep
mkdir -p ~/usv_ws/src && cd ~/usv_ws/src
git clone -b jazzy https://github.com/osrf/vrx.git
git -C vrx checkout 7609d1b

R=/path/to/BloomDreamer_code                        # this release
git -C vrx apply $R/gazebo/vrx/vrx_changes.patch    # the one change to VRX, Section 3.1
cp -r $R/ros2_ws/src/bloom_interfaces $R/ros2_ws/src/bloom_field $R/ros2_ws/src/bloom_env .
bash $R/setup/install_madine_models.sh vrx/vrx_gz $R/gazebo   # lake models and world files, Section 3.2
cp $R/gazebo/config/madine_spawn.yaml ~/usv_ws/

cd ~/usv_ws && sudo rosdep init && rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
python3 -m pip install --break-system-packages -r $R/requirements.txt   # or a venv created with --system-site-packages
```

`setup/setup_env.sh`, `setup/build_vrx.sh` and `setup/patch_sensors.sh` are the scripts the authors used for these steps (with their own paths). `setup/rebuild_vrx.sh`, `setup/switch_mirrors.sh`, `setup/aria_torch.sh` and `setup/install_*.sh` record how the WSL2 machine was prepared (PyTorch wheel, package mirrors); they are documentation, not a supported installer.

### 3.1 The one change to VRX

In `vrx_gz/src/vrx_gz/model.py` the xacro argument `vrx_sensors_enabled` is read from the environment variable `VRX_SENSORS_ENABLED` (default `true`). The learning loop takes the vehicle pose from the Gazebo world-pose topic and does not use the sensor suite, so every experiment script exports `VRX_SENSORS_ENABLED=false` and the WAM-V is spawned without cameras, lidar and GPS. `gazebo/vrx/vrx_changes.patch` is the complete diff of the VRX source tree; `gazebo/vrx/VRX_REVISION.txt` records the commit.

### 3.2 The lake

`gazebo/worlds/madine.sdf` (world `madine`) and `gazebo/worlds/madine_train.sdf` (world `madine_train`) differ only in the world name and in the real-time factor of the physics (100 instead of 1), which lets the headless simulator run faster than real time. Both include two models that are not part of VRX:

* `gazebo/models/madine_terrain`: the heightmap around the lake (512 × 512 cells of 12.56 m, 6429 m × 6429 m, lake surface at z = 0) with the textures `grass.png` and `dirt.png`;
* `gazebo/models/madine_waves`: the `coast_waves` model of VRX, scaled by two in the horizontal plane. Its mesh and shaders are files of VRX and are copied from `models/coast_waves` by `setup/install_madine_models.sh`.

`terrain/build_madine_terrain.py` builds the heightmap, the preview image, the two models and the world file from the shoreline (`madine/madine_poly.json`, OpenStreetMap relation 1181986, also kept as `madine/osm_rel_1181986.json`) and 128 elevation tiles of zoom level 13 (`terrain/fetch_madine_tiles.sh`). The ready-made files are included, so the build is needed only to rebuild the terrain. `ros2_ws/src/bloom_field/prep/prep_mask.py` rasterizes the same shoreline onto the field grid (`bloom_field/data/madine_mask.npy`, `grid_meta.json`), which makes field coordinates equal Gazebo world coordinates.

## 4. Running

### 4.1 Bloom field without the simulator

`ros2_ws/src/bloom_field/test/test_field.py` (started by `scripts/stack_checks/run_field_test.sh`) runs the field node alone and checks the front initialization, the scan service, mass conservation over time and the snapshot service.

### 4.2 The simulator stack

Every experiment script in `scripts/` starts the same three processes and then runs one Python program:

```bash
source /opt/ros/jazzy/setup.bash && source ~/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GZ_SIM_RESOURCE_PATH=$HOME/usv_ws/install/vrx_gazebo/share:$HOME/usv_ws/install/wamv_description/share:$HOME/usv_ws/install/wamv_gazebo/share:$HOME/usv_ws/install/vrx_gz/share/vrx_gz/worlds:$HOME/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_run1                 # any name; keeps parallel instances apart
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=$HOME/usv_ws/madine_spawn.yaml headless:=true &
until timeout 5 gz topic -l | grep -q '^/model/wamv/pose$'; do sleep 3; done    # wait for the vehicle
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true -p layout:=patches -p current_max:=0.05 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose &
sleep 3
```

* `layout:=patches` is the field of the paper's experiments: a random number (2 to 6) of closed bloom patches per reset. `layout:=belt`, a single front, was used in the early development stages.
* `current_max:=0.05` is the peak current in m/s (`0.15` in the disturbance test), `bg_level:=0.12` switches on the realistic field with a background concentration, `patch_max` sets the largest number of patches.
* On WSL2 the scripts also export `GALLIUM_DRIVER=d3d12` and `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`, so that Gazebo renders through WSLg.

### 4.3 Training

The Python programs were run from one flat directory because they import each other as plain modules; `setup/make_rundir.sh <release> <directory>` rebuilds that directory. The world model and the policies are trained offline with PyTorch only (no ROS) from episode datasets (`.npz` with `obs`, `actions`, `rewards`, `vel`, `pose`, `dones`, `episode`). The commands below are those of the launch scripts, with the paths shortened:

```bash
# 1) episodes with the privileged expert on the idealized field  (scripts/data_collection/run_collect_tight.sh)
ros2 run bloom_env collect_dataset --episodes 24 --steps 2400 --hz 12 --expert-frac 1.0 --noise 0.05 \
    --front-finder generic --d-mode nearest --w-pen 0.3 --obs-heading --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 \
    --world madine_train --out datasetT.npz
# episodes driven by a trained policy (policy-matched data):  bloom_env/collect_actor.py, run_rollout_g17d.sh

# 2) world model: Dynamics RSSM, then Environment RSSM   (150 epochs, batch 16, sequence length 32)
python3 train_dual_rssm.py --data datasetT.npz --epochs 150 --batch 16 --seq-len 32 --out wm12

# 3) policy: BC warm start, then rounds of imagination training   (champion recipe: 10 rounds, BC anchor 0.7)
python3 dreamer_server.py --ckpt wm12/dual_rssm.pt --data datasetT.npz --warm gen17d_best.pt \
    --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 \
    --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 --seed 602 --out champB
# per round <out>/round_<r>.pt is written; the best and the last round are kept as dreamer_server_best.pt and dreamer_server.pt

# 4) model-free baseline on the same data
python3 sac_baseline.py --data datasetT.npz --epochs 100000 --batch-size 256 --out sac_actor.pt
```

The commands of all runs, including the world models and the warm-start policies of every generation, are listed in `TRAINING_COMMANDS.md`.

### 4.4 Closed-loop evaluation and containment

```bash
# actor alone: 20 missions of 2,400 steps, trajectory and field snapshots saved
python3 log_episodes.py --ckpt champB.pt --world-ckpt patches_wm12.pt --episodes 20 --steps 2400 \
    --front-finder generic --d-mode nearest --w-pen 0.5 --obs-heading --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 \
    --snap-x 300 --snap-y 170 --device cuda --out stat20_champB.npz
# deployed system: actor with the deployment wrapper, no patch progression
python3 eval_hier.py --ckpt champB.pt --world-ckpt patches_wm12.pt --episodes 20 --steps 2400 --wrap-steps 0 --out stat_hier.npz
# deployed system with patch progression over 4,800 steps, three policies averaged
python3 eval_hier_ens2.py --ckpt champB.pt champJ.pt champM.pt --world-ckpt patches_wm12.pt \
    --episodes 20 --steps 4800 --wrap-steps 800 --out stat_4800_ens.npz
# containment
python3 analyze_hier.py stat20_champB.npz
```

`--wrap-steps N` is the number of control steps the wrapper stays on one patch before it moves to the next (`0`: no progression). The last revision also has an orbit guard: every 60 steps in the circling state it compares the centre of the last 240 positions with the centre of the patch and commands a short transit when the orbit lies more than 3 m outside the patch radius; `--obs-c` appends the fluorometer reading to the observation. `log_expert_snap.py` and `random_snap.py` run the privileged expert and the random policy in the same log format.

The containment of a mission is computed by `analysis/analyze_hier.py` (function `enclose_metric`) from the saved trajectory and the true concentration field: the reference set is the bloom cells (concentration ≥ 0.5) within 90 m of the trajectory centroid, and the containment is the share of these cells that lies inside the convex hull of the trajectory. A mission in which fewer than five bloom cells lie in that window is a no-contact mission and counts as 0 %; a mission is successful when its containment is at least 50 %. The same function is used by `analysis/verify_enclosure.py`.

## 5. From the paper to the code

“Log” is the mission file the launch script writes (under the run directory, Section 7). Where no launch script is listed, the run was started with the same program and the arguments given in the paper.

| Result in the paper | Program | Launch script | Log |
| --- | --- | --- | --- |
| Table 2, Fig. 2a: random policy | `evaluation/random_snap.py` | `scripts/closed_loop/run_random_snap.sh` | `snap_random.npz` (3 missions) |
| Table 2: SAC baseline | `training/sac_baseline.py`, `evaluation/eval_sac.py` | `scripts/closed_loop/run_sac_eval.sh` | `stat_sac.npz` (10) |
| Table 2, Table 3: privileged expert | `evaluation/log_expert_snap.py` | `scripts/closed_loop/run_champb20.sh`, `run_baseline20.sh` (2,400 steps); `scripts/deployment/run_expert4800.sh` (4,800 steps) | `stat20_expert.npz`, `stat_4800_expert.npz` |
| Table 2: gen17d | `ros2_ws/src/dual_rssm/log_episodes.py` | `run_baseline20.sh`, `run_champb20.sh`, `run_gen17d_more.sh`; pooled by `analysis/merge_g17_40.py` | `stat20_gen17d.npz`, `stat20b_gen17d.npz`, `stat40_gen17d.npz` |
| Table 2, Table 4B: champB | `log_episodes.py` | `run_champb20.sh` | `stat20_champB.npz` |
| Table 2: champJ | `log_episodes.py` | `run_champj_raw20.sh` | `stat20_champJ.npz` |
| Table 2, Table 3: deployed system (champB + wrapper), 2,400 steps | `evaluation/eval_hier.py` | `scripts/deployment/run_hier_eval.sh` | `stat_hier_v4.npz` |
| Table 2: deployed system (champJ + wrapper) | `evaluation/eval_hier.py` | `run_hier_eval.sh` (checkpoint argument) | `stat_champJ_v4_20.npz` |
| Table 3: 4,800 steps with patch progression | `evaluation/eval_hier.py` | `run_4800.sh` | `stat_4800_prog.npz` |
| Table 3: 4,800 steps, progression, three policies averaged | `evaluation/eval_hier_ens2.py` | `run_4800e.sh` | `stat_4800_ens.npz` |
| Table S6: 600 steps per patch | `evaluation/eval_hier.py` | `run_4800b.sh` | `stat_4800_wrap600.npz` |
| Table 4A: component ablations | training: `TRAINING_COMMANDS.md`, 2026-10-23; evaluation: `log_episodes.py`; table: `analysis/analyze_stat.py` | `scripts/closed_loop/run_ablate_eval.sh` (4-mission screens), `run_bc_eval.sh` | `abl_<arm>.npz`, `stat_ablate_<arm>.npz` |
| Table 4B: 3 rounds, anchor 0.0, anchor 0.9 | training: `scripts/hpc_jobs/abl_ab_rounds3.sh`, `abl_ab_anchor0.sh`, `abl_ab_anchor9.sh`; evaluation: `log_episodes.py` (10 missions) | | `stat_ab_rounds3.npz`, `stat_ab_anchor0.npz`, `stat_ab_anchor9.npz` |
| Table S4: generations; Table S8: generation-14 sweep | training: `TRAINING_COMMANDS.md`; acceptance tests: `log_episodes.py` | `scripts/closed_loop/run_screen14.sh`, `run_screen17.sh`, `run_final15.sh`, `run_accept18.sh`, `run_accept19.sh` | `scr17_<arm>.npz`, `scrEF_<arm>.npz`, `accept_<arm>.npz` |
| Table S5: seed lottery | training: `TRAINING_COMMANDS.md`, 2026-10-24 (champA … champN); screening: `log_episodes.py` | `run_champ_eval.sh`, `run_screen_efgh.sh` | `stat_<name>.npz` |
| Table S9, Fig. S5: world-model accuracy | `analysis/wm_prediction_eval.py` | | |
| Table S10, Fig. S7: multi-patch patrol | `evaluation/patrol_eval.py`, `evaluation/hierarchical_patrol.py` | `scripts/deployment/run_patrol_final.sh`, `run_hier_patrol.sh`, `run_patrol_eval.sh` | `patrol_result.npz`, `hier_patrol.npz` |
| Table S11: disturbance at three times the training current | `log_episodes.py`; `analysis/analyze_p3a.py` | `run_disturb15.sh`, `run_p3a_p3b.sh` | `disturb15_champB.npz`, `p3a_cur<current>.npz` |
| Table S12: patch scalability | `log_episodes.py`; `analysis/analyze_p3b.py` | `run_p3a_p3b.sh` | `p3b_pmax<count>.npz` |
| Table S13, Fig. 4: realistic field | data: `scripts/data_collection/run_collect_bg.sh`; training: `scripts/hpc_jobs/real_r1.sh` … `real_r6.sh` and `TRAINING_COMMANDS.md`, 2026-10-25; evaluation: `log_episodes.py` (raw actor), `evaluation/eval_hier.py` (with the wrapper) | `run_real_screen.sh`, `run_reals20.sh` | `real_<name>.npz`, `real20_realS.npz`, `real20_realS_v4.npz` |
| Section 3.1: statistical tests and quoted numbers | `analysis/stats_tests.py`, `stats_tests_v2.py`, `stats_fisher.py`, `tost_check.py`, `verify_31_numbers.py` | | |
| Figures 2, 4, 5 and S1, S4, S7, S8, S9 | `figures/make_fig2_baselines_v3.py`, `make_fig4_domain_adapt_v3.py`, `make_fig5_verification_v3.py`, `make_si_map_figs_v2.py`, `make_figS7_patrol_v3.py` | | read the logs above |
| Videos S1–S6 | `rendering/render_topdown.py`, `rendering/render_anim.py` | `scripts/video/run_anim_gen14a.sh` and the other `run_anim_*.sh`, for the generations they cover | |

## 6. Programs

| Program | Role |
| --- | --- |
| `bloom_field/bloom_field/field_node.py`, `physics.py`, `fluorometer.py` | bloom field (advection–diffusion with a wind-driven circulation), services `/bloom/query`, `/bloom/scan`, `/bloom/reset`, `/bloom/snapshot`; fluorometer simulation |
| `bloom_env/bloom_env/env.py`, `reward.py`, `curriculum.py` | Gym-style environment: observation (541 beam ranges normalized by the 20 m range, three body velocities, signed front distance, and with `obs_heading` sine and cosine of the yaw), two thruster commands, reward, curriculum spawn |
| `bloom_env/bloom_env/collect_dataset.py`, `collect_actor.py`, `collect_dagger.py` | episode collection: expert demonstrations, rollouts of a trained actor, DAgger data |
| `dual_rssm/train_dual_rssm.py` | Dual-RSSM world-model training |
| `dual_rssm/imagine.py` | latent-imagination training of actor and value (standalone step) |
| `dual_rssm/dreamer_server.py` | offline continuation: fine-tuning of the environment RSSM and the reward ensemble, BC warm start, rounds of imagination training with a BC anchor |
| `dual_rssm/dreamer_online.py` | online interleaved variant (collect, learn, dream) with DreamerV3 stabilizers |
| `dual_rssm/log_episodes.py` | closed-loop missions of a policy with trajectory and field snapshots |
| `dual_rssm/eval_actor.py`, `fair_eval.py`, `fair_eval_all.py` | closed-loop evaluation of early development stages |
| `evaluation/eval_hier.py` | deployment wrapper around one actor (last revision): circling by the actor, re-anchoring on drift and on offset orbits, an orbit guard, optional patch progression |
| `evaluation/eval_hier_ens2.py` | the same revision with the actions of several actors averaged |
| `evaluation/eval_hierarchical.py`, `eval_hier_one.py`, `eval_hier_ens.py` | earlier revisions of the wrapper (Section 9) |
| `evaluation/eval_ensemble.py`, `eval_smoothed.py` | action averaging and action smoothing without the wrapper (intermediate experiments) |
| `evaluation/log_expert_snap.py`, `random_snap.py`, `eval_sac.py` | privileged expert, random policy and SAC baseline in the mission-log format |
| `evaluation/patrol_eval.py`, `hierarchical_patrol.py` | multi-patch patrol on top of the actor |
| `analysis/analyze_hier.py` | containment metric and aggregate of a mission log |
| `analysis/verify_enclosure.py`, `area_calc.py`, `diagnostics/diag_ceiling.py` | containment figures; area and perimeter of the hull; upper bound of the metric for a patch |
| `analysis/stats_tests.py`, `stats_tests_v2.py`, `stats_fisher.py`, `tost_check.py`, `verify_31_numbers.py` | statistical tests and recomputation of the quoted numbers |
| `analysis/analyze_p3a.py`, `analyze_p3b.py`, `analyze_stat.py` | tables of the disturbance test, the patch-scalability test and the ablation screen |
| `analysis/wm_prediction_eval.py` | world-model prediction error over the 15-step horizon |
| `rendering/render_topdown.py`, `render_anim.py` | supplementary videos (matplotlib and ffmpeg) |
| `figures/` | figures of the paper; `figures/superseded/` holds earlier drafts |

## 7. Paths used in the scripts

| Path | Meaning |
| --- | --- |
| `/root/usv_ws` | ROS 2 workspace (VRX and the three packages), built with colcon |
| `/root/usv_ws/madine_spawn.yaml` | spawn pose of the WAM-V (copy of `gazebo/config/madine_spawn.yaml`) |
| `/root/dual_rssm_data` | the flat run directory: the Python programs, the mission logs and `server/` with the world-model checkpoints |
| `/mnt/d/USV具身20261013/bloom_env_out/server` | policy checkpoints (`champB.pt`, `champJ.pt`, `champM.pt`, `gen17d.pt`, `realS.pt`, `sac_actor.pt`) |
| `/mnt/d/usv_staging` | where the code was kept |
| `/root/madine` | elevation tiles and intermediate files of the terrain build |
| `/root/*.log` | log of each simulator session |
| `D:/…` in `figures/*.py` | archived mission logs read by the figure scripts |

## 8. Checkpoints, datasets and mission logs

These files are not in the archive; they are deposited separately, as stated in the Supporting Information. The scripts expect them under the names used here.

* World models: `patches_wm12.pt` (trained on `datasetT`; used by the champion seeds and by every evaluation on the idealized field), `wm14.pt` (trained on `datasetBG`; realistic field), and those of the other generations (`TRAINING_COMMANDS.md`).
* Policies: `champB.pt`, `champJ.pt`, `champM.pt` (champion recipe, seeds 602, 902, 905), `gen17d.pt`, `gen14e.pt`, `realS.pt` (realistic field, seed 1102), `sac_actor.pt`, and the checkpoints of the other seeds and ablation arms.
* Datasets: `datasetT.npz` (24 expert episodes of 2,400 steps, idealized field, 547-dimensional observations), `datasetBG.npz` (24 episodes on the realistic field), `datasetG18.npz` (8 rollouts of gen17d), `datasetU.npz` (30 further expert episodes), `datasetC2.npz` (with the fluorometer channel), `datasetPATROL.npz`, and the datasets of the earlier generations.
* Mission logs: the `.npz` files named in Section 5.

Without a checkpoint, the evaluation drivers can still be run with a freshly trained policy: `train_dual_rssm.py` and `dreamer_server.py` write the checkpoint files in the format the drivers load.

## 9. What is not in the archive, and what was changed

* The scripts that connected to the authors' GPU server and started the training runs are not included, because they also contained the connection details of the server. The training command of each of these runs was extracted from them automatically and is listed in `TRAINING_COMMANDS.md`.
* A few helper scripts that only polled, fetched or archived results on remote machines are not included, nor are logs, caches, the files of the manuscript preparation, and third-party files (papers, VRX assets).
* The 14 job scripts in `scripts/hpc_jobs/` differ from the originals in one respect only: the account name in the paths `/data/home/<account>/…` was replaced by `YOUR_ACCOUNT`. `MANIFEST.tsv` marks them.
* Every other file is a byte-identical copy of the file as it was last saved.
* The deployment wrapper was revised while the project went on and `evaluation/eval_hier.py` was edited in place, so the release holds its last saved revision (26 October 2026: circling by the actor, two re-anchoring mechanisms, an orbit guard, patch progression and the `--obs-c` option). The 2,400-step missions of Table 2 were run on 24 and 25 October with the wrapper as it was then, without the orbit guard; this state is not kept as a separate file. `analysis/make_v5.py` records how patch progression (version 5) was added to version 4, and `evaluation/eval_hier_one.py` and `evaluation/eval_hier_ens.py` are version 5; `evaluation/eval_hierarchical.py` is version 3. The 4,800-step missions of Table 3 and Table S6 were run with a revision of 26 October that already contained the orbit guard (the run logs of these missions show its messages); `evaluation/eval_hier_ens2.py` is that revision with the actions of several actors averaged.

## 10. Third-party software and data

* VRX (Virtual RobotX), © Open Source Robotics Foundation and the RobotX community, Apache-2.0, `https://github.com/osrf/vrx`.
* ROS 2 and Gazebo Sim (Open Source Robotics Foundation); PyTorch, NumPy, SciPy, Matplotlib, Pillow.
* Shoreline: © OpenStreetMap contributors, Open Database License (ODbL), `https://www.openstreetmap.org/copyright`.
* Elevation: AWS Terrain Map tiles; the paper cites the Copernicus Digital Elevation Model, © European Union and ESA, 2021.

## 11. License

The code written by the authors is released under the MIT License; the license text is in `LICENSE`. The metadata of the three ROS 2 packages (`package.xml`, `setup.py`) declares Apache-2.0. Third-party software and data keep their own licenses (Section 10).
