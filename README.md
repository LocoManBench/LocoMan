<p align="left">
  <kbd><strong>English</strong></kbd> &nbsp; <a href="./README.zh-CN.md"><kbd>简体中文</kbd></a>
</p>

<h1 align="center">LocoMan: A Large-Scale Dataset and Benchmark for Whole-Body Humanoid Loco-Manipulation</h1>

<p align="center">
  <a name="authors"></a>
  <a href="https://zhutengjie.github.io/">Tengjie Zhu</a><sup>1,*</sup>,
  <a href="#authors">Guanzhu Ren</a><sup>1,*</sup>,
  <a href="https://tianshuoy.github.io/">Tianshuo Yang</a><sup>2,*</sup>,
  <a href="#authors">Fulong Liu</a><sup>1,*</sup>,
  <a href="#authors">Yuyao Zhu</a><sup>1,*</sup>,<br>
  <a href="#authors">Jiancong Ma</a><sup>3</sup>,
  <a href="#authors">Jiacheng Yang</a><sup>4</sup>,
  <a href="#authors">Guanyu Cai</a><sup>1</sup>,
  <a href="#authors">Quanbao Lin</a><sup>1</sup>,
  <a href="#authors">Zhongshan Liu</a><sup>5</sup>,
  <a href="#authors">Ru Ying</a><sup>5</sup>,<br>
  <a href="https://datascience.hku.hk/people/ping-luo/">Ping Luo</a><sup>2</sup>,
  <a href="https://english.seiee.sjtu.edu.cn/english/detail/842_802.htm">Xiaokang Yang</a><sup>1</sup>,
  <a href="https://liangxuy.github.io/">Liang Xu</a><sup>6,†</sup>,
  <a href="https://daodaofr.github.io/">Yichao Yan</a><sup>1,‡</sup>,
  <a href="https://yaomarkmu.github.io/">Yao Mu</a><sup>1,‡</sup>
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
  &nbsp;·&nbsp; <a href="https://drive.google.com/drive/folders/1VSfycQ6iNaoTe6nPKhNxd_BC05ldmFKb?usp=sharing"><strong>Google Drive</strong></a>
</p>

<p align="center">
  <a href="./teaser.pdf"><img src="./assets/teaser.png" width="100%" alt="LocoMan paper overview showing humanoid tasks, the evaluation leaderboard, motion diversity and zero-shot transfer to a real robot."></a>
</p>

## News

- **December 2026** — We released data for **36 tasks across six categories**, including raw demonstration trajectories and first-person observations rendered in MuJoCo and packaged in LeRobot format. The accompanying scripts check task success in each evaluation scene. [Download the release](#download-and-directory-layout)

## TO DO List

- ☐ 5. Release all data rendered in Isaac Sim and the corresponding evaluation code.
- ☐ 4. Release Isaac Sim data for 36 tasks.
- ☐ 3. Release data for all 121 tasks and Isaac Sim evaluation code for 36 tasks.
- ✅ 2. Release policy checkpoints for 26 MuJoCo tasks.
- ✅ 1. Release data and MuJoCo evaluation code for 36 tasks.

## About

LocoMan is a dataset and benchmark for studying how humanoid robots use whole-body motion to coordinate locomotion and manipulation. It groups 121 tasks into six categories according to the movements they require. This repository provides data and code for 36 of those tasks.

1. **Replayable demonstrations.** Each raw recording pairs a MuJoCo scene snapshot with a CSV trajectory of the robot and objects. The scene includes the calibrated left head camera used for that task.
2. **MuJoCo-rendered LeRobot data.** The LeRobot v2.1 dataset contains 4,549 episodes and 2,574,111 frames at 50 Hz. It pairs first-person RGB with robot state, SONIC actions and language instructions.
3. **Training, inference and automated evaluation.** The GR00T N1.7 and WB-WAM examples fine-tune on the same dataset. During evaluation, each policy receives the current MuJoCo camera image and robot state, and the SONIC 1.1 controller executes its actions. Both policies use the same 20 fixed initial scenes per task, for **720 trials per policy**.

## Download and directory layout

The original data and training assets contain 62,496 files (115.2 GB) across four folders and are available on Hugging Face and Google Drive. The full Hugging Face download also includes the two fine-tuned policy checkpoints (18.96 GB). Clone the code first and run the remaining commands from the repository root. [Hugging Face dataset](https://huggingface.co/datasets/Zhutengjie/LocoMan) · [Google Drive](https://drive.google.com/drive/folders/1VSfycQ6iNaoTe6nPKhNxd_BC05ldmFKb?usp=sharing)

```bash
git clone https://github.com/LocoManBench/LocoMan.git
cd LocoMan
```

The following commands download all four folders from Hugging Face into the clone.

```bash
python -m pip install huggingface_hub
hf download Zhutengjie/LocoMan --repo-type dataset --include '*/*' --local-dir .
```

For just the LeRobot dataset, use `--include 'data/sonic_six_mujoco_left/*'`.

For Google Drive, extract the downloaded folders next to `train/` and `eval/`. You can verify the model files with `(cd models && sha256sum -c SHA256SUMS)`.

```text
LocoMan/
├── data/                          # demonstrations and evaluation scenes
│   ├── raw_trajectories/          # Raw trajectories
│   ├── sonic_six_mujoco_left/     # LeRobot dataset
│   └── eval_tasks_six_categories/ # Evaluation scenes
├── mujoco/                        # robot and scene assets
├── sonic/                         # SONIC controller and licenses
├── models/                        # GR00T and WB-WAM training and inference weights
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

Run the commands below from the repository root after downloading the evaluation assets and completing the installation. Both launchers use all visible GPUs by default and honor `CUDA_VISIBLE_DEVICES`.

### Evaluate the released checkpoints

Choose a policy below to test one MuJoCo scene from `Upper-Body-Manipulation/task3`. If you already have the checkpoint, run its `bash` command directly. To run the full benchmark of 36 tasks and 20 scenes per task, remove the line containing `--tasks` and `--num-scenes`. [Hugging Face](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/models) · [ModelScope](https://www.modelscope.ai/models/zhutengjie/LocoMan)

**GR00T N1.7 (`checkpoint-70000`)**

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . --include 'models/gr00t/checkpoint-70000/*'
bash eval/sync_eval_mujoco_gr00t/run.sh all \
  --tasks Upper-Body-Manipulation/task3 --num-scenes 1 \
  --checkpoint models/gr00t/checkpoint-70000
```

**WB-WAM (`step_015000`)**

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . --include 'models/wbwam/wbwam_sonic_six_mujoco_left/checkpoints/state/step_015000/*'
bash eval/sync_eval_mujoco_wbwam/run.sh all \
  --tasks Upper-Body-Manipulation/task3 --num-scenes 1 \
  --checkpoint models/wbwam/wbwam_sonic_six_mujoco_left/checkpoints/state/step_015000/step_015000.pt
```

### Evaluate your own checkpoint

Replace the example path for your policy and run its command to evaluate the full benchmark. To test just one scene, append `--tasks Upper-Body-Manipulation/task3 --num-scenes 1`.

```bash
bash eval/sync_eval_mujoco_gr00t/run.sh all \
  --checkpoint "/path/to/gr00t/checkpoint-<step>"

bash eval/sync_eval_mujoco_wbwam/run.sh all \
  --checkpoint "/path/to/wbwam/checkpoints/state/step_XXXXXX"
```

For GR00T, pass the fine-tuned checkpoint directory. For WB-WAM, keep the matching `checkpoints/weights/step_XXXXXX.pt`, `config.yaml` and `dataset_stats.json` in the training output tree. You can also pass a standalone `step_XXXXXX.pt` file with `config.yaml` and `dataset_stats.json` beside it.

### Evaluation settings and results

Both policies start from the mean of the densest group of standing first frames in the six-category demonstrations, calibrated under SONIC in MuJoCo. The reset preserves each scene's horizontal position and heading. Each trial runs 0.4 seconds of SONIC standing control before the first policy observation and the start of the task clock. Use `--initial-pose xml --settle-seconds 0` to reproduce a direct XML start.

The calibrated stance ships with the evaluator. To regenerate it, run `eval/.venv/bin/python -m eval.sync_eval_mujoco.build_standing_pose <six-category-demonstration-root>` from the repository root.

Batch runs update `report.md`, `summary.csv` and `summary.json` in the evaluator's `results/all/<checkpoint>_<timestamp>/` directory. Each long-horizon trial scores the fraction of subtasks observed in instruction order. Every subtask has equal weight, earned credit persists, and completing every subtask counts as a full success. Each scene's `result.json` records subtask names and completion times.

Whole-Body Coordination Task 2 allows 40 seconds after warmup. The hourglass entering the bottom drawer earns 0.5. When the drawer is within 10 cm of fully closed (inclusive) with the hourglass still inside, the score reaches 1.0. Scoring uses the positions of the hourglass and drawer.

Pass the saved episode directory containing `model.mjb` and `trajectory.npz` to export first-person, third-person and side-by-side videos using the evaluation environment.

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
