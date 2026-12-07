<p align="left">
  <kbd><strong>English</strong></kbd> &nbsp; <a href="./README.zh-CN.md"><kbd>简体中文</kbd></a>
</p>

<h1 align="center">LocoMan: A Large-Scale Dataset and Benchmark for Whole-Body Humanoid Loco-Manipulation</h1>

<p align="center">
  Tengjie Zhu<sup>1,*</sup>, Guanzhu Ren<sup>1,*</sup>, Tianshuo Yang<sup>2,*</sup>, Fulong Liu<sup>1,*</sup>, Yuyao Zhu<sup>1,*</sup>,<br>
  Jiancong Ma<sup>3</sup>, Jiacheng Yang<sup>4</sup>, Guanyu Cai<sup>1</sup>, Quanbao Lin<sup>1</sup>, Zhongshan Liu<sup>5</sup>, Ru Ying<sup>5</sup>,<br>
  Ping Luo<sup>2</sup>, Xiaokang Yang<sup>1</sup>, Liang Xu<sup>6,†</sup>, Yichao Yan<sup>1,‡</sup>, Yao Mu<sup>1,‡</sup>
</p>

<p align="center">
  <sup>1</sup> Shanghai Jiao Tong University &nbsp; <sup>2</sup> University of Hong Kong &nbsp; <sup>3</sup> United Arab Emirates University<br>
  <sup>4</sup> Zhejiang University &nbsp; <sup>5</sup> Baidu &nbsp; <sup>6</sup> Beijing Zhongguancun Academy<br>
  <sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Project leader &nbsp; <sup>‡</sup> Co-corresponding authors
</p>

<p align="center">
  <a href="https://zhutengjie.github.io/LocoMan_page/"><strong>Project Website</strong></a>
  &nbsp;·&nbsp; <a href="https://arxiv.org/abs/2612.01678"><strong>arXiv Paper</strong></a>
  &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/Zhutengjie/LocoMan"><strong>Hugging Face</strong></a>
  &nbsp;·&nbsp; <a href="https://www.modelscope.ai/models/zhutengjie/LocoMan"><strong>ModelScope</strong></a>
  &nbsp;·&nbsp; <a href="https://drive.google.com/drive/folders/1VSfycQ6iNaoTe6nPKhNxd_BC05ldmFKb?usp=sharing"><strong>Google Drive</strong></a>
</p>

<p align="center">
  <a href="./teaser.pdf"><img src="./assets/teaser.png" width="100%" alt="LocoMan paper overview showing humanoid tasks, the evaluation leaderboard, motion diversity and zero-shot transfer to a real robot."></a>
</p>

## News

- **December 2026** — We released data for **36 tasks across six categories**, including raw demonstration trajectories and first-person observations rendered in MuJoCo and packaged in LeRobot format. The accompanying scripts check task success in each evaluation scene. [Download the release](#download-and-directory-layout)

## About

LocoMan is a dataset and benchmark for studying how humanoid robots use whole-body motion to coordinate locomotion and manipulation. It groups 121 tasks into six categories according to the movements they require. This repository provides data and code for 36 of those tasks.

1. **Replayable demonstrations.** Each raw recording pairs a MuJoCo scene snapshot with a CSV trajectory of the robot and objects. The scene includes the calibrated left head camera used for that task.
2. **MuJoCo-rendered LeRobot data.** The LeRobot v2.1 dataset contains 4,549 episodes and 2,574,111 frames at 50 Hz. It pairs first-person RGB with robot state, SONIC actions and language instructions.
3. **Training, inference and automated evaluation.** The GR00T N1.7 and WB-WAM examples fine-tune on the same dataset. During evaluation, each policy receives the current MuJoCo camera image and robot state, and the SONIC 1.1 controller executes its actions. Both policies use the same 20 fixed initial scenes per task, for **720 trials per policy**.

## Download and directory layout

All three download sources contain the same four folders (115.2 GB total). Clone the code first and run the remaining commands from the repository root. [Hugging Face](https://huggingface.co/datasets/Zhutengjie/LocoMan) · [ModelScope](https://www.modelscope.ai/models/zhutengjie/LocoMan) · [Google Drive](https://drive.google.com/drive/folders/1VSfycQ6iNaoTe6nPKhNxd_BC05ldmFKb?usp=sharing)

```bash
git clone https://github.com/LocoManBench/LocoMan.git
cd LocoMan
```

Choose one of the following download methods.

```bash
# Hugging Face
python -m pip install huggingface_hub
hf download Zhutengjie/LocoMan --repo-type dataset --include '*/*' --local-dir .
```

```bash
# ModelScope (requires Git LFS)
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://www.modelscope.ai/zhutengjie/LocoMan.git ../LocoMan-assets
git -C ../LocoMan-assets lfs pull && \
  mv ../LocoMan-assets/data ../LocoMan-assets/mujoco ../LocoMan-assets/sonic ../LocoMan-assets/models .
```

For Google Drive, extract the downloaded folders next to `train/` and `eval/`. You can verify the model files with `(cd models && sha256sum -c SHA256SUMS)`.

```text
LocoMan/
├── data/                          # demonstrations and evaluation scenes
│   ├── raw_trajectories/          # Raw trajectories
│   ├── sonic_six_mujoco_left/     # LeRobot dataset
│   └── eval_tasks_six_categories/ # Evaluation scenes
├── mujoco/                        # robot and scene assets
├── sonic/                         # SONIC controller and licenses
├── models/                        # GR00T and WB-WAM training weights
├── train/                         # training launchers and source
├── eval/                          # policy inference, scoring, replay and visualization
└── setup_env.sh
```

Task numbers restart at `task1` in each category. Use the full ID, such as `Upper-Body-Manipulation/task3`, to match a recording to its evaluation task. In the LeRobot dataset, `meta/episodes.jsonl` records the `task_id` and `source_recording` for each episode.

## Installation

On an x86-64 Ubuntu 22.04 or 24.04 server, install an NVIDIA driver compatible with CUDA 12.8 and use BF16-capable GPUs for training and policy inference. The setup script creates the Python environments and uses `sudo` if system packages are missing. On a multi-node cluster, run setup on each node.

```bash
bash setup_env.sh
git lfs install --local
git lfs pull --include="eval/sync_eval_mujoco_wbwam/text_embeddings/*.pt"
```

Git LFS supplies the cached WB-WAM task text embeddings. For a smaller installation, run `bash train/setup_env.sh` for training, `bash eval/setup_env.sh` for policy evaluation, or `bash eval/setup_env.sh --sim-only` for replay and video export. The launchers select their own Python environments. On NVIDIA servers with graphics support, MuJoCo renders with EGL.

## Replay a demonstration

Both modes restore the recorded robot and object poses from CSV and use the task's calibrated first-person camera, `head_camera_left`. For replay alone, install the environment with `bash eval/setup_env.sh --sim-only`.

### Browse a whole task in the live viewer

From a graphical desktop or an X11 forwarding session with OpenGL support, pass the **task directory** to `--view`. This opens a MuJoCo window and plays the first recording in directory-name order.

```bash
bash eval/replay_raw.sh data/raw_trajectories/Upper-Body-Manipulation/task3 --view
```

Press **Space** to pause or resume, **7** to replay the current recording, **8** to advance, and **Esc** to exit. Playback holds the final frame of each recording for inspection.

### Render one recording offline

To export an MP4 on a headless server, pass a **single recording directory** containing `data.csv` and `model_snapshot/`. This example exports `20260824_153532_g1_sim` from `task3`.

```bash
bash eval/replay_raw.sh data/raw_trajectories/Upper-Body-Manipulation/task3/20260824_153532_g1_sim \
  --output results/task3-20260824_153532.mp4
```

The default export includes the full recording at 50 FPS. If you omit `--output`, the video is saved under `results/raw_replay/<category>/<task>/<recording>/first_person.mp4`.

<a id="训练"></a>

## Training

Both launchers read the released LeRobot dataset. Batch size is per GPU. Training uses all visible GPUs by default and supports multi-node Slurm and DLC allocations with shared data, model assets and output paths. On first use, sign in with your own SwanLab account. Set `SWANLAB_MODE=offline` to log locally.

**GR00T N1.7**

```bash
bash train/launcher_gr00t_n17_dlc.sh \
  --dataset-path data/sonic_six_mujoco_left \
  --output-dir results/training/gr00t \
  --batch-size 4
```

**WB-WAM**

```bash
DATASET_PATH="$PWD/data/sonic_six_mujoco_left" \
OUTPUT_DIR="$PWD/results/training/wbwam" \
BATCH_PER_GPU=1 \
bash train/launcher_wbwam_mujoco.sh
```

GR00T initialization uses `models/gr00t/GR00T-N1.7-3B` and `models/gr00t/Cosmos-Reason2-2B`. WB-WAM uses `models/wbwam/base/` and `models/wbwam/pretrain/step_037617.pt`. If those weights are missing after downloading, the following helpers fetch them. For gated models, use a Hugging Face account with access.

```bash
train/.venv-gr00t/bin/python train/scripts/download_gr00t_n17.py
train/.venv-wbwam/bin/python train/repo/WB-WAM-Official/training/scripts/download_sonic_assets.py \
  --output models/wbwam
```

## Policy inference and evaluation

Both launchers use all visible GPUs by default and honor `CUDA_VISIBLE_DEVICES`.

To run the full benchmark, replace the example path with your fine-tuned checkpoint and run the corresponding command. For WB-WAM, keep the matching `checkpoints/weights/`, `config.yaml` and `dataset_stats.json` in the training output tree when passing a state directory.

```bash
bash eval/sync_eval_mujoco_gr00t/run.sh all \
  --checkpoint "/path/to/gr00t/checkpoint-<step>"
bash eval/sync_eval_mujoco_wbwam/run.sh all \
  --checkpoint "/path/to/wbwam/checkpoints/state/step_XXXXXX"
```

To test a single scene first, append `--tasks Upper-Body-Manipulation/task3 --num-scenes 1` to either command. Each run writes per-scene trajectories and a `summary.csv` under the corresponding evaluator's `results/` directory. Pass the saved episode directory containing `model.mjb` and `trajectory.npz` to export first-person, third-person and side-by-side videos using the evaluation environment.

```bash
bash eval/visualize.sh /path/to/saved/episode
```

## Citation

If you use LocoMan in your research, please cite the [paper](https://arxiv.org/abs/2612.01678).

```bibtex
@article{zhu2026locoman,
  title   = {{LocoMan}: A Large-Scale Dataset and Benchmark for Whole-Body Humanoid Loco-Manipulation},
  author  = {Zhu, Tengjie and Ren, Guanzhu and Yang, Tianshuo and Liu, Fulong and
             Zhu, Yuyao and Ma, Jiancong and Yang, Jiacheng and Cai, Guanyu and
             Lin, Quanbao and Liu, Zhongshan and Ying, Ru and Luo, Ping and
             Yang, Xiaokang and Xu, Liang and Yan, Yichao and Mu, Yao},
  journal = {arXiv preprint arXiv:2612.01678},
  year    = {2026}
}
```

Third-party components retain their upstream licenses. The release includes the SONIC license and asset notices in `sonic/`. [GR00T license](eval/sync_eval_mujoco_gr00t/vendor/LICENSE) · [WB-WAM license](eval/sync_eval_mujoco_wbwam/vendor/WBWAM_LICENSE) · [openpi license](eval/sync_eval_mujoco_wbwam/vendor/OPENPI_LICENSE)

## Feedback

We welcome new policies, results and questions from the community. If you find a problem or have a suggestion, please [open a GitHub issue](https://github.com/LocoManBench/LocoMan/issues).
