# WB-WAM + ScaleBFM mode 4 on DLC

Historical upstream experiment. LocoMan ships the SONIC training launcher. [Training guide](../../../../README.md#训练)

[中文说明](SCALEBFM_MODE4_zh.md)

Set the Alibaba Cloud DLC **PyTorch job startup command**, once per node, to:

```bash
bash /path/to/upstream-workspace/launcher_wbwam_scalebfm_mode4_dlc.sh
```

Mount the complete workspace at the same absolute path on every node, including the existing
`repo/WB-WAM-Official/.venv`, models, datasets, source videos and text cache. Reuse the WB-WAM
Python 3.10 / CUDA 12.8 environment and its FFmpeg, compiler and Python headers; see
[environment setup](SONIC_MUJOCO.md). This launcher starts training; it does not submit a cloud job.
It consumes DLC's node-level `WORLD_SIZE/RANK` and `NPROC_PER_NODE/MASTER_ADDR/MASTER_PORT`
([Alibaba Cloud reference](https://help.aliyun.com/zh/pai/general-environment-variables)).
Do not add another torchrun wrapper. Explicit `NNODES/NODE_RANK/NUM_GPUS` override DLC values.

| Setting | Default |
| --- | --- |
| Source dataset | `datasets/scalebfm_0_1_1_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm` |
| Output | `outputs/wbwam_scalebfm_mode4_sonic_0_1_1` |
| Initial weights | `models/WB-WAM/pretrain/step_037617.pt` |
| Text cache | `cache/wbwam/text/scalebfm_mode4_mujoco` |
| Batch / accumulation | 1 per GPU / 4; effective batch 64 on 16 GPUs |
| Training | 15,000 optimizer steps; LR 1e-4; BF16; ZeRO-2; gradient checkpointing |
| Checkpoints | Every 2,000 steps; retain 4 complete checkpoints |
| Tracking | SwanLab cloud, project `wbwam-g1-scalebfm-mode4-mujoco` |

Both pretrained video/action experts are trained; VAE and T5 remain frozen. The backbone is
strictly checked against the official checkpoint. Only six interface tensors are reset for the new
46D state / 47D action semantics. The original SONIC launcher retains its existing defaults.
Environment variables override defaults (`DATASET_PATH`, `OUTPUT_DIR`, `BATCH_PER_GPU`, `GRAD_ACCUM`,
etc.); relative paths use the workspace root. Effective batch is nodes × GPUs/node × batch/GPU ×
accumulation. `GRAD_ACCUM=auto` derives an exact integer from `GLOBAL_BATCH_SIZE`.

The source matches the GR00T mode-4 launcher: merged SONIC 0 + 1.1, 14,509 episodes. WB-WAM samples
7,044,022 full windows from 14,507 sufficiently long episodes because its video loss has no tail
padding mask. Each sample uses the left RGB camera (224×224 letterbox), current 43 reordered joints
plus gravity, and H40 actions at 50 Hz. Nine supervised video frames have offsets 0,5,…,40.

The five bodies are pelvis, left/right ankle roll links, and left/right wrist yaw links, in that
order. Each stores xyz + row-major rot6d, followed by two binary hand-close labels (47D total).
Stored targets already represent achieved t+1 body poses: no second time shift is applied.
All 40 targets share the observation-time pelvis XY/heading anchor, with anchor z=0. This anchor
is auxiliary geometry and is excluded from the 46D model state. Pose normalization uses
`meta/relative_stats_heading_h40.json` per timestep, with q01/q99 clipping; hands stay 0/1.
The source parquet/video/metadata are unchanged. H50, other control modes and other video timing
are rejected. Normalization and geometry metadata are saved in the training output for resume.

From the workspace root, prepare text once for a new dataset/cache, then validate:

```bash
CUDA_VISIBLE_DEVICES=0 bash launcher_wbwam_scalebfm_mode4_dlc.sh --prepare-text
bash launcher_wbwam_scalebfm_mode4_dlc.sh --check-data
bash launcher_wbwam_scalebfm_mode4_dlc.sh --inspect-checkpoint
bash launcher_wbwam_scalebfm_mode4_dlc.sh --check-assets
bash launcher_wbwam_scalebfm_mode4_dlc.sh --dry-run
bash launcher_wbwam_scalebfm_mode4_dlc.sh --smoke-test
```

Text preparation uses real Wan T5 embeddings for all 76 unique prompts. `TEXT_DEVICE=cpu` avoids
GPU use. `--check-data` needs neither weights nor a GPU. Smoke runs two optimizer steps with the
selected batch/accumulation, saves a complete checkpoint under `OUTPUT_DIR_smoke`, and disables
SwanLab. Choose an unused output path for repeated smoke runs. On shared GPUs, optional
`WBWAM_CUDA_MEMORY_LIMIT_GIB` caps each training process's PyTorch allocator; normal jobs are uncapped.

Resume from `OUTPUT_DIR/checkpoints/state/step_XXXXXX` with `--resume PATH`. It restores the saved
dataset, text cache, batch, accumulation and model configuration, and requires the original total GPU
count and mount path. A SONIC checkpoint is not a mode-4 resume checkpoint.
The run writes `metrics.jsonl`, `initialization.json`, `config.yaml`, `dataset_stats.json` and `swanlab_run.json`.

## Validation on 2026-11-16

31 tests and 9 subtests passed, including original SONIC regressions, both DLC launchers,
real rows/video boundaries, mode-4 geometry against the existing pi05 implementation,
H40 quantiles, saved statistics and tiny-MoT gradients. All 76 real T5 embeddings and
1,645 pretrained backbone tensors (6,020,658,368 parameters) passed validation.

The actual launcher completed two optimizer steps on **4 A100 80GB GPUs**, with batch/GPU=1,
accumulation=4, BF16 and ZeRO-2, using the full merged dataset and pretrained WB-WAM model.
Losses were **1.6232966** and **1.5018427**; video/action losses and gradient norms were finite.
A complete step-2 checkpoint, including optimizer/trainer state, was saved and all four
workers exited successfully. A transient NAS read stall required retrying startup; dependencies
and training settings were unchanged. Two-node DLC commands were checked for both node ranks;
an actual DLC cross-node job has not been submitted.

Evidence: `outputs/wbwam_mode4_validation_20261116/verification.json`, `tests.log`,
`smoke_retry.log`, and `full_retry_smoke/checkpoints/state/step_000002/complete.json`.
