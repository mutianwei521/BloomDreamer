# Training commands

Command line of every training run that the authors started on their GPU server, in chronological order.

The launch scripts themselves are not part of the release because they also contained the connection details
of the server. This file was extracted from them automatically: only the words of each training command were
copied, the interpreter path was dropped and shell variables were replaced by the values assigned in the same
script. `{a|b|c}[seed]` gives the seed list a script iterated over. The time shown is the last modification of
the launch script, not necessarily the start of the run, and a command being listed does not record whether the
run was completed or which checkpoint was used in the paper; DOCUMENTATION.md says which run stands behind each table.

Paths are relative to the server's code directory (`../data` holds the datasets, world-model checkpoints and
warm-start policies; `../runs/<name>` receives the checkpoints of a run, the best one being
`dreamer_server_best.pt`). The flags are documented by `python dreamer_server.py --help`.
The world model of a run is `train_dual_rssm.py --data <dataset> --out ../data/<wm>`; the policy runs then use
`--ckpt ../data/<wm>/dual_rssm.pt`.


## 2026-10-14

- 20:51 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/dreamer_online_v2.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 1 --finetune-epochs 6 --dream-epochs 120 --out ../runs/smoke`
_double-check GPUs still idle before launching_
- 20:53 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/dreamer_online_v2.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --out ../runs/baseline`
- 20:53 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/dreamer_online_v2.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 3e-4 --out ../runs/aggressive`
- 21:34 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/dreamer_online_v2.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 1 --finetune-epochs 4 --dream-epochs 100 --out ../runs/smoke2`
- 21:35 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/dreamer_online_v2.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --out ../runs/baseline`
- 21:35 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/dreamer_online_v2.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 3e-4 --out ../runs/aggressive`
- 22:19 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/dreamer_online_v2.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -50 --out ../runs/elite`
- 22:19 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/dreamer_online_v2.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --horizon 25 --out ../runs/horizon25`
- 22:27 `dreamer_server.py --ckpt ../data/dual_rssm.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --out ../runs/cold`
- 22:27 `dreamer_server.py --ckpt ../data/dual_rssm.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --warm ../data/dreamer_online_v2.pt --actor-lr 1e-4 --polyak 0.995 --out ../runs/polyak0995`
- 22:27 `dreamer_server.py --ckpt ../data/dual_rssm.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --warm ../data/dreamer_online_v2.pt --actor-lr 1e-4 --seed-min-ret -2000 --out ../runs/wideseeds`
- 22:27 `dreamer_server.py --ckpt ../data/dual_rssm.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz --rounds 6 --finetune-epochs 250 --dream-epochs 20000 --warm ../data/dreamer_online_v2.pt --actor-lr 3e-5 --out ../runs/slowlr`

## 2026-10-15

_upload policy-matched dataset + gen1 winner checkpoint_
- 09:38 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/gen1_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --out ../runs/gen2a`
- 09:38 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../data/gen1_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -2500 --out ../runs/gen2b`
_smoke both new flags_
- 21:24 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset3.npz --rounds 1 --finetune-epochs 4 --dream-epochs 30 --rew-min-ret -500 --optimism 0.5 --out ../runs/smoke3`
- 21:24 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --rew-min-ret -500 --out ../runs/gen3a_purereward`
- 21:24 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --optimism 0.5 --out ../runs/gen3b_optimistic`

## 2026-10-16

- 10:11 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset3.npz --rounds 1 --finetune-epochs 3 --dream-epochs 30 --bc-init 200 --out ../runs/smoke4`
- 10:11 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --bc-init 3000 --out ../runs/gen4a_bc`
- 10:11 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --bc-init 3000 --rew-min-ret -500 --out ../runs/gen4b_bc_expert`
_smoke with traceback check this time_
- 10:17 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset3.npz --rounds 1 --finetune-epochs 3 --dream-epochs 30 --bc-init 300 --out ../runs/smoke4b`
- 10:17 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --bc-init 3000 --out ../runs/gen4a_bc`
- 10:17 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --bc-init 3000 --rew-min-ret -500 --out ../runs/gen4b_bc_expert`
- 10:22 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset3.npz --rounds 1 --finetune-epochs 3 --dream-epochs 30 --bc-init 1500 --out ../runs/smoke4c`
- 10:23 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset3.npz --rounds 1 --finetune-epochs 3 --dream-epochs 30 --bc-init 3000 --out ../runs/smoke4d`
- 10:23 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --bc-init 5000 --out ../runs/gen4a_bc`
- 10:23 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --bc-init 5000 --rew-min-ret -500 --out ../runs/gen4b_bc_expert`
- 12:40 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset3.npz --rounds 1 --finetune-epochs 3 --dream-epochs 40 --bc-init 300 --bc-anchor 1.0 --out ../runs/smoke5`
- 12:41 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --bc-init 5000 --rew-min-ret -500 --bc-anchor 1.0 --out ../runs/gen5_anchor`
- 12:41 `dreamer_server.py --ckpt ../data/dual_rssm.pt --warm ../runs/gen2b/dreamer_server_best.pt --data ../data/dataset.npz ../data/dataset2.npz ../data/dataset3.npz ../data/dataset4.npz --rounds 8 --finetune-epochs 250 --dream-epochs 20000 --actor-lr 1e-4 --seed-min-ret -3500 --bc-init 5000 --rew-min-ret -500 --bc-anchor 0.1 --out ../runs/gen5_soft`
_1) fresh world model on patch data_
- 18:47 `train_dual_rssm.py --data ../data/datasetP.npz --epochs 120 --batch 16 --seq-len 32 --out ../data/patches_wm`
- 19:56 `train_dual_rssm.py --data ../data/datasetPall.npz --epochs 120 --batch 16 --seq-len 32 --out ../data/patches_wm2`
- 20:22 `dreamer_server.py --ckpt ../data/patches_wm2/dual_rssm.pt --data ../data/datasetPall.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-init 8000 --bc-min-ret -1200 --out ../runs/patches_bc3`
_belt task: v2 world model + expert demos_
- 20:47 `dreamer_server.py --ckpt ../data/dual_rssm.pt --data ../data/dataset3.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-init 12000 --seed 21 --bc-min-ret -500 --out ../runs/belt_bc_s21`
- 20:47 `dreamer_server.py --ckpt ../data/dual_rssm.pt --data ../data/dataset3.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-init 12000 --seed 22 --bc-min-ret -500 --out ../runs/belt_bc_s22`
_patches task: WM1 + P demos (the proven combo)_
- 20:47 `dreamer_server.py --ckpt ../data/patches_wm/dual_rssm.pt --data ../data/datasetP.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-init 12000 --seed 31 --bc-min-ret -3000 --out ../runs/patch_bc_s31`
- 20:47 `dreamer_server.py --ckpt ../data/patches_wm/dual_rssm.pt --data ../data/datasetP.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-init 20000 --seed 32 --bc-min-ret -3000 --out ../runs/patch_bc_20k`
_wave 2: DAgger BC — two variants on GPUs 0/1_
- 21:08 `dreamer_server.py --ckpt ../data/patches_wm/dual_rssm.pt --data ../data/datasetP.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-dagger ../data/daggerP_bal.npz --bc-init 10000 --seed 41 --out ../runs/dagger_r1a`
- 21:08 `dreamer_server.py --ckpt ../data/patches_wm/dual_rssm.pt --data ../data/datasetP.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-dagger ../data/daggerP_bal.npz --bc-init 20000 --seed 42 --out ../runs/dagger_r1b`
- 21:16 `dreamer_server.py --ckpt ../data/dual_rssm.pt --data ../data/dataset3.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-dagger ../data/daggerB.npz --bc-init 12000 --seed 51 --out ../runs/dagger_belt_a`
- 21:16 `dreamer_server.py --ckpt ../data/patches_wm/dual_rssm.pt --data ../data/datasetP.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-dagger ../data/daggerP_bal.npz --bc-init 30000 --seed 43 --out ../runs/dagger_r1c`

## 2026-10-17

_patches DAgger v2: near-dominant labels (+ original demos mixed)_
- 00:07 `dreamer_server.py --ckpt ../data/patches_wm/dual_rssm.pt --data ../data/datasetP.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-dagger ../data/daggerP_v2.npz --bc-init 5000 --bc-min-ret -3000 --seed 61 --out ../runs/dagger2_mix`
- 00:07 `dreamer_server.py --ckpt ../data/patches_wm/dual_rssm.pt --data ../data/datasetP.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-dagger ../data/daggerP_v2.npz --seed 62 --out ../runs/dagger2_only`
_belt DAgger v2: same recipe + original demos_
- 00:07 `dreamer_server.py --ckpt ../data/dual_rssm.pt --data ../data/dataset3.npz --rounds 1 --finetune-epochs 3 --dream-epochs 3 --bc-dagger ../data/daggerB_v2.npz --bc-init 5000 --bc-min-ret -500 --seed 63 --out ../runs/dagger2_belt`
_1) world model v3: curated demos + on-policy coverage (52 eps)_
- 00:48 `train_dual_rssm.py --data ../data/datasetG6.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm3`
_2) wait for WM then launch three gentle-dreaming arms_
- 00:48 `dreamer_server.py --ckpt ../data/patches_wm3/dual_rssm.pt --data ../data/datasetG6.npz --warm ../data/patches_bc.pt --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.3 --seed 71 --out ../runs/gen6a`
- 00:48 `dreamer_server.py --ckpt ../data/patches_wm3/dual_rssm.pt --data ../data/datasetG6.npz --warm ../data/patches_bc.pt --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --seed 72 --out ../runs/gen6b`
- 00:48 `dreamer_server.py --ckpt ../data/patches_wm3/dual_rssm.pt --data ../data/datasetG6.npz --warm ../data/patches_bc.pt --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 1.0 --seed 73 --out ../runs/gen6c`
- 09:10 `train_dual_rssm.py --data ../data/datasetG6B.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/belt_wm3`
- 09:10 `dreamer_server.py --ckpt ../data/belt_wm3/dual_rssm.pt --data ../data/datasetG6B.npz --warm ../data/gen1_best.pt --bc-init 5000 --bc-min-ret -500 --seed-min-ret -500 --rounds 3 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -500 --dream-epochs 2000 --seed 81 --out ../runs/gen6belt_a`
- 09:10 `dreamer_server.py --ckpt ../data/belt_wm3/dual_rssm.pt --data ../data/datasetG6B.npz --warm ../data/gen1_best.pt --bc-init 5000 --bc-min-ret -500 --seed-min-ret -500 --rounds 3 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -500 --dream-epochs 2000 --bc-anchor 0.3 --seed 82 --out ../runs/gen6belt_b`
- 09:20 `train_dual_rssm.py --data ../data/datasetG7.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm4`
- 09:20 `dreamer_server.py --ckpt ../data/patches_wm4/dual_rssm.pt --data ../data/datasetG7.npz --warm ../runs/gen6b/dreamer_server_best.pt --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --seed 91 --out ../runs/gen7a`
- 09:20 `dreamer_server.py --ckpt ../data/patches_wm4/dual_rssm.pt --data ../data/datasetG7.npz --warm ../runs/gen6b/dreamer_server_best.pt --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.3 --seed 92 --out ../runs/gen7b`
- 12:17 `train_dual_rssm.py --data ../data/datasetG7w.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm5`
- 12:17 `dreamer_server.py --ckpt ../data/patches_wm5/dual_rssm.pt --data ../data/datasetG7w.npz --warm ../data/patches_bc.pt --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --seed 95 --out ../runs/gen8a`
- 12:17 `dreamer_server.py --ckpt ../data/patches_wm5/dual_rssm.pt --data ../data/datasetG7w.npz --warm ../data/patches_bc.pt --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.3 --seed 96 --out ../runs/gen8b`
- 14:47 `train_dual_rssm.py --data ../data/datasetPw.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm6`
- 14:47 `dreamer_server.py --ckpt ../data/patches_wm6/dual_rssm.pt --data ../data/datasetPw.npz --warm ../data/patches_bc.pt --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 2 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.3 --seed 97 --out ../runs/gen9a`
- 14:47 `dreamer_server.py --ckpt ../data/patches_wm6/dual_rssm.pt --data ../data/datasetPw.npz --warm ../data/patches_bc.pt --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 2 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.3 --bc-anchor 1.0 --seed 98 --out ../runs/gen9b`
- 20:08 `train_dual_rssm.py --data ../data/datasetOH.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm7`
_obs is 547-dim now; the WM checkpoint stores the sizes so eval/log just work_
- 20:08 `dreamer_server.py --ckpt ../data/patches_wm7/dual_rssm.pt --data ../data/datasetOH.npz --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 2 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --seed 101 --out ../runs/gen10a`
- 20:08 `dreamer_server.py --ckpt ../data/patches_wm7/dual_rssm.pt --data ../data/datasetOH.npz --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 2 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.3 --seed 102 --out ../runs/gen10b`

## 2026-10-18

- 02:11 `train_dual_rssm.py --data ../data/datasetC.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm8`
- 02:11 `dreamer_server.py --ckpt ../data/patches_wm8/dual_rssm.pt --data ../data/datasetC.npz --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 2 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --seed 111 --out ../runs/gen11a`
- 02:11 `dreamer_server.py --ckpt ../data/patches_wm8/dual_rssm.pt --data ../data/datasetC.npz --bc-init 5000 --bc-min-ret -3000 --seed-min-ret -3000 --rounds 2 --finetune-epochs 100 --actor-lr 1e-4 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.3 --seed 112 --out ../runs/gen11b`
_gen11b's new-reward data. Low actor LR for gentle fine-tuning._
- 10:49 `dreamer_server.py --ckpt ../data/patches_wm8/dual_rssm.pt --data ../data/datasetC.npz --warm ../runs/gen10b/dreamer_server_best.pt --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --dream-epochs 2000 --seed 121 --out ../runs/gen12a`
- 10:49 `dreamer_server.py --ckpt ../data/patches_wm8/dual_rssm.pt --data ../data/datasetC.npz --warm ../runs/gen10b/dreamer_server_best.pt --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.3 --seed 122 --out ../runs/gen12b`

## 2026-10-21

- 15:24 `train_dual_rssm.py --data ../data/datasetC5.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm9`
- 15:24 `dreamer_server.py --ckpt ../data/patches_wm9/dual_rssm.pt --data ../data/datasetC5.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --dream-epochs 2000 --seed 131 --out ../runs/gen13a`
- 15:24 `dreamer_server.py --ckpt ../data/patches_wm9/dual_rssm.pt --data ../data/datasetC5.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.3 --seed 132 --out ../runs/gen13b`
- 17:11 `train_dual_rssm.py --data ../data/datasetD.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm10`
- 17:11 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 0.5 --seed 141 --out ../runs/gen14a`
- 17:11 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --rounds 3 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --dream-epochs 2000 --bc-anchor 1.0 --seed 142 --out ../runs/gen14b`
_c: mid anchor; d: longer dreams (dense reward finally dream-visible); e: more rounds_
- 18:07 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.7 --dream-epochs 2000 --rounds 3 --seed 143 --out ../runs/gen14c`
- 18:07 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 4000 --rounds 3 --seed 144 --out ../runs/gen14d`
- 18:08 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --seed 145 --out ../runs/gen14e`
- 19:11 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 3 --actor-lr 3e-5 --seed 146 --out ../runs/gen14f`
- 19:11 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 3 --actor-lr 1e-5 --seed 147 --out ../runs/gen14g`
- 19:11 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 3 --actor-lr 1e-4 --seed 148 --out ../runs/gen14h`
- 19:11 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen12a/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 3 --actor-lr 3e-5 --seed 149 --out ../runs/gen14i`

## 2026-10-22

- 00:43 `train_dual_rssm.py --data ../data/datasetEall.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm11`
- 00:43 `dreamer_server.py --ckpt ../data/patches_wm11/dual_rssm.pt --data ../data/datasetEall.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --seed 151 --out ../runs/gen15a`
- 00:43 `dreamer_server.py --ckpt ../data/patches_wm11/dual_rssm.pt --data ../data/datasetEall.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --seed 152 --out ../runs/gen15b`
- 07:30 `dreamer_server.py --ckpt ../data/patches_wm11/dual_rssm.pt --data ../data/datasetEall.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --seed 153 --out ../runs/gen15c`
- 07:30 `dreamer_server.py --ckpt ../data/patches_wm11/dual_rssm.pt --data ../data/datasetEall.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --seed 154 --out ../runs/gen15d`
- 07:30 `dreamer_server.py --ckpt ../data/patches_wm11/dual_rssm.pt --data ../data/datasetEall.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --seed 155 --out ../runs/gen15e`
- 07:30 `dreamer_server.py --ckpt ../data/patches_wm11/dual_rssm.pt --data ../data/datasetEall.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --seed 156 --out ../runs/gen15f`
_safety: confirm GPU 1 still only hosts OUR dreamer procs_
- 08:57 `train_dual_rssm.py --data ../data/datasetT.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm12`
- 08:57 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --seed 171 --out ../runs/gen17a`
- 08:57 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --seed 172 --out ../runs/gen17b`
- 09:08 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --bc-init 5000 --bc-min-ret -60000 --seed 171 --out ../runs/gen17a`
- 09:08 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-anchor 0.5 --dream-epochs 2000 --rounds 5 --bc-init 5000 --bc-min-ret -60000 --seed 172 --out ../runs/gen17b`
- 09:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-init 5000 --bc-min-ret -60000 --bc-anchor 0.5 --seed 173 --out ../runs/gen17c`
- 09:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-init 5000 --bc-min-ret -60000 --bc-anchor 0.7 --seed 174 --out ../runs/gen17d`
- 09:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-init 5000 --bc-min-ret -60000 --bc-anchor 0.5 --seed 175 --out ../runs/gen17e`
- 10:39 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-init 5000 --bc-min-ret -60000 --bc-anchor 0.5 --seed 176 --out ../runs/gen17f`
- 19:18 `train_dual_rssm.py --data ../data/datasetG18all.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm13`
- 19:18 `dreamer_server.py --ckpt ../data/patches_wm13/dual_rssm.pt --data ../data/datasetG18all.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-anchor 0.7 --seed 181 --out ../runs/gen18a`
- 19:18 `dreamer_server.py --ckpt ../data/patches_wm13/dual_rssm.pt --data ../data/datasetG18all.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-anchor 0.7 --seed 182 --out ../runs/gen18b`
- 22:53 `train_dual_rssm.py --data ../data/datasetBG.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm14`
- 22:53 `dreamer_server.py --ckpt ../data/patches_wm14/dual_rssm.pt --data ../data/datasetBG.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-anchor 0.7 --seed 191 --out ../runs/gen19a`
- 22:53 `dreamer_server.py --ckpt ../data/patches_wm14/dual_rssm.pt --data ../data/datasetBG.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-anchor 0.7 --seed 192 --out ../runs/gen19b`

## 2026-10-23

_A1: BC-only (no dreaming) — baseline for "does dreaming help?"_
- 09:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 3 --bc-anchor 0.7 --dream-epochs 0 --rounds 1 --seed 201 --out ../runs/ablate_bc_only`
_A2: no BC anchor — ablation for anchor contribution_
- 09:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 3 --bc-anchor 0.7 --bc-anchor 0 --seed 202 --out ../runs/ablate_no_anchor`
_A3: single reward head — ablation for ensemble_
- 09:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 3 --bc-anchor 0.7 --ens-size 1 --seed 203 --out ../runs/ablate_single_head`
_A4: unfrozen dynamics — ablation for frozen dynamics RSSM_
- 09:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 3 --bc-anchor 0.7 --unfreeze-dyn --seed 204 --out ../runs/ablate_unfreeze`
_A5: no BC init at all — pure dreaming from random actor_
- 09:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 3 --bc-anchor 0.7 --no-bc-init --seed 205 --out ../runs/ablate_no_bc`
_A6: short dreams (500 vs 2000) — ablation for dream budget_
- 09:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 3 --bc-anchor 0.7 --dream-epochs 500 --seed 206 --out ../runs/ablate_short_dream`
- 10:01 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 3 --bc-anchor 0.7 --ens-size 1 --seed 203 --out ../runs/ablate_single_head`
- 13:07 `train_dual_rssm.py --data ../data/datasetPATROL.npz --epochs 150 --batch 16 --seq-len 32 --out ../data/patches_wm15`
- 13:07 `dreamer_server.py --ckpt ../data/patches_wm15/dual_rssm.pt --data ../data/datasetPATROL.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-anchor 0.7 --seed 301 --out ../runs/gen_patrol_a`
- 13:07 `dreamer_server.py --ckpt ../data/patches_wm15/dual_rssm.pt --data ../data/datasetPATROL.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 5 --bc-anchor 0.7 --seed 302 --out ../runs/gen_patrol_b`

## 2026-10-24

_4 seeds in parallel across available GPUs_
- 08:57 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-init 5000 --bc-min-ret -3000 --dream-epochs 2000 --rounds 8 --bc-anchor 0.7 --seed 501 --out ../runs/champ_a`
- 08:57 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen14e/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-init 5000 --bc-min-ret -3000 --dream-epochs 2000 --rounds 8 --bc-anchor 0.7 --seed 502 --out ../runs/champ_b`
_Method A: gen17d continuation, 10 rounds for stability (d_scale=2.5)_
- 09:19 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 --seed 601 --out ../runs/champA`
- 09:19 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 --seed 602 --out ../runs/champB`
_Method B: gen14e data (d_scale=4.0) with gen17d warm start_
- 09:19 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-init 5000 --bc-min-ret -3000 --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 --seed 603 --out ../runs/champC`
- 09:19 `dreamer_server.py --ckpt ../data/patches_wm10/dual_rssm.pt --data ../data/datasetD.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -3000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -3000 --bc-init 5000 --bc-min-ret -3000 --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 --seed 604 --out ../runs/champD`
_15 rounds for thorough optimization within expert constraints_
- 09:29 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 15 --bc-anchor 0.9 --seed 701 --out ../runs/champE`
_Moderate anchor 0.8 + 12 rounds (between A and E)_
- 09:29 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 12 --bc-anchor 0.8 --seed 702 --out ../runs/champF`
_Variant 1: Pure BC (no dreaming at all)_
- 10:29 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetALL.npz --seed-min-ret -60000 --finetune-epochs 0 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 10000 --bc-min-ret -60000 --dream-epochs 0 --rounds 1 --bc-anchor 0 --seed 801 --out ../runs/bc_pure`
_Variant 2: BC + mini-dream (200 epochs, anchor=1.0)_
- 10:29 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetALL.npz --warm ../runs/bc_pure/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 50 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 10000 --bc-min-ret -60000 --dream-epochs 200 --rounds 2 --bc-anchor 1.0 --seed 802 --out ../runs/bc_minidream`
_Pure BC (no dreaming)_
- 10:42 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --seed-min-ret -60000 --finetune-epochs 0 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 10000 --bc-min-ret -60000 --dream-epochs 0 --rounds 1 --bc-anchor 0 --seed 801 --out ../runs/bc_pure`
_Mini-dream (200 epochs, anchor 1.0)_
- 10:42 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --seed-min-ret -60000 --finetune-epochs 50 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 10000 --bc-min-ret -60000 --dream-epochs 200 --rounds 2 --bc-anchor 1.0 --seed 802 --out ../runs/bc_minidream`
_Launch champG/H: continue from champB best with same recipe, new seeds_
- 13:44 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/champB/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 8 --bc-anchor 0.7 --seed 801 --out ../runs/champG`
- 13:44 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/champB/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 8 --bc-anchor 0.6 --seed 802 --out ../runs/champH`
`for s in "${!SEEDS[@]}"; do`
- 19:48 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetT.npz --warm ../runs/gen17d/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 --seed {I=901|J=902|K=903|L=904|M=905|N=906}[s] --out ../runs/champ$s`

## 2026-10-25

`for s in "${!SEEDS[@]}"; do`
- 10:11 `dreamer_server.py --ckpt ../data/patches_wm12/dual_rssm.pt --data ../data/datasetTU.npz --warm ../runs/champB/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 8 --bc-anchor 0.7 --seed {P=1001|Q=1002}[s] --out ../runs/champ$s`
`for s in "${!W[@]}"; do`
- 13:38 `dreamer_server.py --ckpt ../data/patches_wm14/dual_rssm.pt --data ../data/datasetBG.npz --warm ../runs/champB/dreamer_server_best.pt --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 --dream-epochs 2000 --rounds 6 --bc-anchor 0.7 --seed {R=1101|S=1102}[s] --out ../runs/real$s`
