# WB-WAM post-training on LocoMan

[中文及完整操作示例](SONIC_MUJOCO_zh.md)

This workspace adaptation uses the official WB-WAM architecture, pretrained experts, and video/action
flow-matching losses with the SONIC action interface. The launcher reads the recorded LeRobot v2.1
videos from `data/sonic_six_isaacsim_left` by default. Set `DATASET_PATH=data/sonic_six_mujoco_left`
to train on MuJoCo images instead.

- Observation: current left RGB frame, letterboxed to 224×224; current 46-channel state ordered as
  left leg, right leg, waist, left arm, right arm, left hand, right hand, projected gravity.
- Action: 64 SONIC motion-token channels, left close, right close. Hand labels remain binary (0=open).
  Actions retain native 50 Hz row alignment. State/token normalization uses the dataset q01/q99 with
  clipping and constant-channel handling; hands are not quantile-normalized.
- Default horizon: 40 actions; 9 video frames at row offsets 0,5,...,40. All training windows contain
  complete future supervision. The Isaac Sim set has 18,000 episodes and 10,140,688 eligible windows.
  The MuJoCo set has 4,549 episodes and 2,392,151 eligible windows.
  All eligible data is used for training; no held-out evaluation is claimed. For the official longer
  temporal setting use `NUM_VIDEO_FRAMES=33 VIDEO_STRIDE=4` (128 actions).
- Initialization: official pretrain step 037617. All backbone tensors must match exactly. Only the
  action input/output projections and proprio projection (six tensors) are newly initialized because
  the old 96-channel interface has different semantics. A report is saved as `initialization.json`.
- Training: both experts, BF16, ZeRO-2, real per-layer gradient checkpointing, frozen VAE and cached T5.
  The joint MoT path is patched to implement checkpointing; the trainer enters the distributed forward
  wrapper. VAE encoding is eager. LR 1e-4, weight decay .01, cosine with 5% warmup, 15,000 steps.

From the LocoMan root, install the training environments and validate the data and assets.

```bash
bash train/setup_env.sh
train/.venv-wbwam/bin/python train/repo/WB-WAM-Official/training/scripts/download_sonic_assets.py --output models/wbwam
bash train/launcher_wbwam_mujoco.sh --check-data
bash train/launcher_wbwam_mujoco.sh --check-assets
bash train/launcher_wbwam_mujoco.sh
```

The launcher uses all visible GPUs and allocated nodes. The default microbatch is 1 per GPU with 64 accumulation steps. Text embeddings are shared with evaluation at `eval/sync_eval_mujoco_wbwam/text_embeddings/`. Run `--prepare-text` for additional task prompts.

Global rank zero records the cloud run with the user's SwanLab account. Each run writes metrics to its output directory. Set `SWANLAB_MODE=offline` for local-only tracking. To restore the model, optimizer, scheduler and sampler state, pass `--resume /path/to/checkpoints/state/step_XXXXXX` with the original world size and shared paths. [Distributed training and setup](../../../../README.md#训练)
