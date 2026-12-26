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
</p>

<p align="center">
  <a href="./teaser.pdf"><img src="./assets/teaser.png" width="100%" alt="LocoMan paper overview showing humanoid tasks, the evaluation leaderboard, motion diversity and zero-shot transfer to a real robot."></a>
</p>

## About

LocoMan is a dataset and benchmark for whole-body humanoid loco-manipulation. It covers **121 tasks in six categories**, from picking up an object to carrying it while walking. The [50 Hz CSV collection](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/data/LocoMan_all) contains 14,573 recordings across all 121 tasks. A **36-task benchmark** adds replayable scene snapshots, first-person videos and automatic scoring.

**Isaac Sim is the default for training data and evaluation images.** GR00T N1.7 and WB-WAM train on recorded left-eye RGB, robot state, SONIC actions and language instructions. During evaluation, Isaac Sim renders the robot and task objects against 3D Gaussian Splatting (3DGS) backgrounds. MuJoCo advances the physics and runs the SONIC 1.1 controller in both evaluation modes.

[Leaderboards](#leaderboards) · [RUA rules](#rua-evaluation-rules) · [Download](#download-and-directory-layout) · [Training](#training) · [Isaac Sim evaluation](#isaac-sim-evaluation) · [MuJoCo evaluation](#mujoco-evaluation) · [Replay](#replay-a-demonstration)

| LeRobot v2.1 training set | Tasks | Episodes | Frames at 50 Hz |
| --- | ---: | ---: | ---: |
| Isaac Sim + 3DGS (default) | 36 | 18,000 | 10,860,688 |
| MuJoCo | 36 | 4,549 | 2,574,111 |

Each Isaac Sim task has 500 episodes. Some episodes reuse a demonstration with a different background.

## Leaderboards

We will maintain two separate leaderboards for policy results, one for each task set.

| Leaderboard | Task coverage | Evaluation status |
| --- | --- | --- |
| **LocoMan-Base** | The 36 released benchmark tasks across all six categories | Available now |
| **LocoMan-All** | All 121 tasks in the dataset | **Coming Soon** |

The [Isaac Sim](#isaac-sim-evaluation) and [MuJoCo](#mujoco-evaluation) commands below both evaluate **LocoMan-Base** using the same 20 initial scenes per task. One attempt per scene gives **720 trials per policy**. The CSV trajectories for all 121 tasks are already available while we prepare the LocoMan-All evaluation.

### RUA evaluation rules

- The time limit for each attempt is **twice the task's baseline** in `eval_timeouts.json`. All subtasks share this limit. The clock measures simulation time after warmup. A timeout counts as one failed attempt.
- We will report **success rates within 1, 2 and 3 attempts**. For each limit, we measure the fraction of initial scenes in which the agent completes the full task at least once within that many attempts.
- Agents may study **human demonstrations** and derive reusable skills on their own. Human-in-the-loop guidance during evaluation is prohibited. Participants may not handcraft or tune sets of prompts for individual tasks.
- The only permitted observations are **proprioception, global localization of the robot root, and first-person RGB and depth images**. During evaluation, agents must not read privileged information from the evaluation set, simulator or scorer, including ground-truth object positions and collision boxes.

## News

- **December 16, 2026** — We released the [CSV trajectories for all 121 tasks](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/data/LocoMan_all) and the [WB-WAM checkpoint at step 15,000](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/models/wbwam/wbwam_sonic_six_isaacsim_left/checkpoints/state/step_015000) trained on Isaac Sim images.
- **December 14, 2026** — The [Isaac Sim release](#isaac-sim-evaluation) adds 18,000 training episodes, 65 GS backgrounds with matching HDR lighting, and synchronized stereo RGB and left-camera depth during evaluation.
- **December 2026** — We released [replayable demonstrations](#replay-a-demonstration), MuJoCo training images and [MuJoCo evaluation](#mujoco-evaluation) for 36 tasks.

We plan to extend the rendered training sets and Isaac Sim evaluation to all 121 tasks.

## Download and directory layout

Install Git LFS, clone the code, and run the remaining commands from the project root. [Hugging Face](https://huggingface.co/datasets/Zhutengjie/LocoMan) hosts the data, scene assets and model weights. Git LFS supplies the WB-WAM text embeddings.

```bash
git clone https://github.com/LocoManBench/LocoMan.git
cd LocoMan
git lfs install --local
git lfs pull --include="eval/sync_eval_mujoco_wbwam/text_embeddings/*.pt"
python -m pip install -U huggingface_hub
```

**Choose the download for your task.** For a first evaluation with the released WB-WAM policy, go straight to [Isaac Sim evaluation](#isaac-sim-evaluation). For fine-tuning, follow [Training](#training). Each section downloads only the files it uses. Neither workflow needs the full CSV collection.

<details>
<summary>LocoMan-Base (36 tasks), including both training sets, evaluation assets and weights</summary>

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include '*/*' --exclude 'data/LocoMan_all/*'
(cd models && sha256sum -c SHA256SUMS)
```

If you use the full download, skip the individual `hf download` commands for training, evaluation and replay.

</details>

<details>
<summary>All 121 tasks in CSV format (206.37 GB)</summary>

The collection contains 7,737,166 frames at 50 Hz. It includes a [task manifest](https://huggingface.co/datasets/Zhutengjie/LocoMan/blob/main/data/LocoMan_all/task_manifest.json) and checksums. For scene snapshots and videos, use the 36-task benchmark.

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . --include 'data/LocoMan_all/*'
(cd data/LocoMan_all && sha256sum -c SHA256SUMS)
```

</details>

```text
LocoMan/
├── data/
│   ├── sonic_six_isaacsim_left/   # default left-eye training set
│   ├── isaacsim_gs/               # G1 USD model, 65 USDZ backgrounds and HDR maps
│   ├── eval_tasks_six_categories/ # 36 tasks, 20 initial scenes per task
│   ├── sonic_six_mujoco_left/     # optional MuJoCo training set
│   ├── raw_trajectories/          # 36 tasks with scene snapshots
│   └── LocoMan_all/               # CSV trajectories for all 121 tasks
├── mujoco/                        # shared physics and scene assets
├── sonic/                         # SONIC controller and licenses
├── models/                        # GR00T and WB-WAM weights
├── train/                         # training launchers and source
├── eval/                          # evaluation, scoring and replay
└── setup_env.sh
```

The CSV manifest uses global task IDs 1–121. The benchmark restarts numbering in each category, so use the full name, such as `Upper-Body-Manipulation/task3`. In both training sets, `meta/episodes.jsonl` links `task_id` to `source_recording`. Two tasks share a prompt, giving 35 instructions for 36 tasks.

## Installation

Use an x86-64 Ubuntu 22.04 or 24.04 server with a CUDA 12.8-compatible NVIDIA driver and BF16-capable GPUs for training and inference. Isaac Sim rendering also needs an RTX GPU with Vulkan support. Setup creates the Python environments and uses `sudo` for missing system packages. Run it on each node in a distributed job.

| Goal | Command |
| --- | --- |
| Training and both evaluation modes | `bash setup_env.sh` |
| Training only | `bash train/setup_env.sh` |
| Isaac Sim evaluation, including the policy servers | `bash eval/setup_isaacsim.sh` |
| MuJoCo evaluation only | `bash eval/setup_env.sh` |
| Training and MuJoCo evaluation only | `bash setup_env.sh --mujoco` |
| Replay and video export only | `bash eval/setup_env.sh --sim-only` |

Choose one installation path. The sections below show the individual setup commands. Skip them if you already installed the corresponding environments. Before launching Isaac Sim, see the [renderer setup](#isaac-sim-evaluation).

<a id="训练"></a>

## Training

### Isaac Sim training data (default)

Both launchers read `data/sonic_six_isaacsim_left` (101.0 GB). The videos already contain the rendered left-eye images, so you can train without installing Isaac Sim or downloading the GS backgrounds.

```bash
bash train/setup_env.sh
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'data/sonic_six_isaacsim_left/*'
```

Choose a policy. Each launcher uses all visible GPUs by default. Batch size is per GPU. For Slurm or DLC, share the data, model and output directories across nodes. Sign in to SwanLab on first use or set `SWANLAB_MODE=offline` to log locally.

**WB-WAM** uses the Wan base models and WB-WAM pretraining weights. The launcher keeps its original filename for compatibility. It writes to `results/training/wbwam_sonic_six_isaacsim_left/`.

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/wbwam/base/*' --include 'models/wbwam/pretrain/*'
bash train/launcher_wbwam_mujoco.sh --check-data
BATCH_PER_GPU=1 bash train/launcher_wbwam_mujoco.sh
```

**GR00T N1.7** uses GR00T-N1.7-3B and Cosmos-Reason2-2B. It writes to `results/training/gr00t_n17_g1_sonic_six_isaacsim_left/`.

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/gr00t/GR00T-N1.7-3B/*' --include 'models/gr00t/Cosmos-Reason2-2B/*'
bash train/launcher_gr00t_n17_dlc.sh --batch-size 4
```

<details>
<summary>Fetch missing initialization weights from their original repositories</summary>

Use a Hugging Face account with access to the gated models. Run the helper for your policy.

```bash
train/.venv-gr00t/bin/python train/scripts/download_gr00t_n17.py
train/.venv-wbwam/bin/python train/repo/WB-WAM-Official/training/scripts/download_sonic_assets.py \
  --output models/wbwam
```

</details>

### MuJoCo training data (optional)

Use the same training environment and initialization weights. Download the MuJoCo videos and choose one of the two launch commands. The default output directories end in `sonic_six_mujoco_left` to keep the runs separate.

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . --include 'data/sonic_six_mujoco_left/*'

# WB-WAM
DATASET_PATH=data/sonic_six_mujoco_left BATCH_PER_GPU=1 bash train/launcher_wbwam_mujoco.sh

# GR00T N1.7
bash train/launcher_gr00t_n17_dlc.sh --dataset-path data/sonic_six_mujoco_left --batch-size 4
```

Use `OUTPUT_DIR` for WB-WAM or `--output-dir` for GR00T to set another output directory.

<a id="policy-inference-and-evaluation"></a>
<a id="isaac-sim-and-3dgs-first-person-evaluation"></a>

## Isaac Sim evaluation

`bash eval/run.sh` evaluates WB-WAM with Isaac Sim and 3DGS by default. An isolated Isaac Sim process receives robot and object poses at 50 Hz. Each policy queries the calibrated left camera at the start of an action chunk. Evaluation uses the fixed scenes and controller assets below. You can skip both LeRobot training sets.

### Install and download evaluation assets

Review the [NVIDIA Omniverse license](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html). If you accept it, set `OMNI_KIT_ACCEPT_EULA=YES` in each shell that launches Kit.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
bash eval/setup_isaacsim.sh
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'data/isaacsim_gs/*' --include 'data/eval_tasks_six_categories/*' \
  --include 'mujoco/*' --include 'sonic/*'
```

The 6.3 GB GS package contains the G1 model, backgrounds and HDR maps. The `mujoco/` and `sonic/` directories supply the shared physics assets and controller.

The script installs the evaluation environments and a separate Python 3.12 renderer under `.tools/isaacsim/` with [Isaac Sim 6.0.0.1](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_python.html) and a pinned Isaac Lab 2.3.2 checkout patched for rigid-body replay. Use `--renderer-only` if you already ran `eval/setup_env.sh`, or `--sim-only` for a smoke test without policy servers. Set `LOCOMAN_ISAAC_RUNTIME` before installation and evaluation to use another installation directory.

### Evaluate the released WB-WAM checkpoint

Download [WB-WAM step 15,000](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/models/wbwam/wbwam_sonic_six_isaacsim_left/checkpoints/state/step_015000) trained on `sonic_six_isaacsim_left` (12.04 GB) and the shared Wan VAE. Keep `config.yaml` and `dataset_stats.json` next to the weights. Each training set has its own normalization statistics.

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/wbwam/wbwam_sonic_six_isaacsim_left/checkpoints/state/step_015000/*' \
  --include 'models/wbwam/base/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth'
```

Check the 720 scene assignments without launching Kit, then run one trial on GPU 0.

```bash
bash eval/run.sh --dry-run
bash eval/run.sh --gpus 0 --tasks Upper-Body-Manipulation/task3 --num-scenes 1
```

To run all 720 LocoMan-Base trials, use the following command. It uses all visible GPUs with one simulation worker per GPU. Set `CUDA_VISIBLE_DEVICES` to restrict the devices.

```bash
bash eval/run.sh
```

### Evaluate your own checkpoint

Use `--checkpoint` to select the model. These examples use the default training outputs. Adjust the step number to match your run. Add `--tasks Upper-Body-Manipulation/task3 --num-scenes 1` to test one scene.

```bash
bash eval/run.sh wbwam \
  --checkpoint results/training/wbwam_sonic_six_isaacsim_left/checkpoints/state/step_015000

bash eval/run.sh gr00t \
  --checkpoint results/training/gr00t_n17_g1_sonic_six_isaacsim_left/checkpoint-70000
```

For WB-WAM training states, keep the matching `checkpoints/weights/step_XXXXXX.pt`, `config.yaml` and `dataset_stats.json` in the training output tree. For standalone inference weights, pass the `.pt` file and keep the two metadata files beside it.

GR00T expects a fine-tuned checkpoint directory and `models/gr00t/Cosmos-Reason2-2B/`. The Isaac Sim launcher looks for the local GR00T training output shown above. The published GR00T checkpoint was trained on MuJoCo images and is listed under [MuJoCo evaluation](#mujoco-evaluation).

### Check the renderer and scene assignments

To check the cameras without a policy checkpoint, run a short standing trial. Use a fresh output directory each time. A standing trial typically ends with `timeout` and does not count toward the benchmark score.

```bash
bash eval/sync_eval_mujoco_wbwam/run_gs.sh --smoke-test \
  --task Upper-Body-Manipulation/task3 --scene scene_00 \
  --timeout 0.4 --record-chunks --output results/isaacsim-smoke
```

For a camera-only installation and test, download the scene and controller assets first, then run `bash eval/setup_isaacsim.sh --smoke-test results/isaacsim-smoke` in place of the full evaluator setup and standing trial. The first Kit launch may take several minutes to compile shaders.

[gs_scenes.json](eval/isaacsim/gs_scenes.json) fixes each task's ordered backgrounds, XYZ position in metres, XYZ rotation in degrees, exposure, HDR dome lighting and camera pitch. The 283 placements share 65 USDZ/HDR pairs. Scene number `n` selects entry `n % len(scenes)` starting at `scene_00`. Slicing, retries and GPU assignment preserve the mapping. For the task above, `LOCOMAN_GS_SCENE=0637_841444` pins one allowed background. Set `LOCOMAN_GS_ROOT` to relocate the asset directory. Batch runs write `gs_scenes.tsv` and each trial saves its settings in `result.json`.

### Read synchronized RGB and depth

[`GSCamera.render_observation(data)`](eval/sync_eval_mujoco/gs_camera.py) returns a dictionary with `head_camera_left`, `head_camera_right` and `depth_head_camera_left` from one render. The two RGB images have a 0.12 m baseline. Depth aligns with the left image.

Custom policies can read all three channels. The bundled policy adapters forward only left RGB to their model servers. The first observation is always saved. Add `--record-chunks` to save every policy query in `chunks/*_observation.npz`. The evaluation loop adds the batch and time dimensions shown below.

| Policy observation | NPZ key | Shape and type |
| --- | --- | --- |
| `obs["video"]["head_camera_left"]` | `video_head_camera_left` | `(1, 1, 376, 672, 3)`, uint8 RGB |
| `obs["video"]["head_camera_right"]` | `video_head_camera_right` | `(1, 1, 376, 672, 3)`, uint8 RGB |
| `obs["depth"]["head_camera_left"]` | `depth_head_camera_left` | `(1, 1, 376, 672)`, float32 metres |

Depth is the distance in metres along the left optical axis. For each observation, the renderer projects the NuRec Gaussians from the current camera pose and estimates background depth from accumulated opacity. It accounts for the scene floor and tests the RTX depth of the G1 and task meshes against the room to resolve occlusion. Background depth is an estimate, especially at thin edges or reflective surfaces. Missing values and depths outside 0.01–100 m are stored as zero.

The renderer reads the same USDZ files as RGB. If you installed an earlier renderer, refresh its dependencies with `bash eval/setup_isaacsim.sh --renderer-only`. The recorded training videos remain left-eye RGB.

```python
import numpy as np

with np.load("results/isaacsim-smoke/scene_00/chunks/000000_observation.npz") as obs:
    left = obs["video_head_camera_left"][0, 0]
    right = obs["video_head_camera_right"][0, 0]
    depth_m = obs["depth_head_camera_left"][0, 0]
    valid_depth = depth_m > 0
```

Use `--video` for the standard left-eye and third-person videos. To also export `depth.mp4` and `rgb_depth.mp4` (left RGB beside depth), replay a saved trajectory with the evaluation XML and assets available.

```bash
bash eval/sync_eval_mujoco_wbwam/run_gs.sh render results/isaacsim-smoke/scene_00 --depth-video
```

The previews use a logarithmic Turbo scale from 0.15 m (red) to 6 m (violet). Black indicates missing depth. Use the NPZ values for measurements.

Replay uses the placement and lighting saved in `result.json`. For older runs with absolute GS paths, the renderer looks for the same scene and training plan in the release config and checks the USDZ and HDR file sizes. Replay replaces the standard videos in the episode directory and leaves the recorded NPZ files unchanged. Copy the episode directory first if you want to keep the original videos.

<a id="evaluate-the-released-checkpoints"></a>

## MuJoCo evaluation

Pass `--mujoco` before the policy name to use MuJoCo for both rendering and physics. This selects the corresponding MuJoCo-trained checkpoint. Both renderers use the same tasks, initial poses and scoring. If you already installed the Isaac Sim evaluator and downloaded its shared assets, skip the first block.

```bash
bash eval/setup_env.sh
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'data/eval_tasks_six_categories/*' --include 'mujoco/*' --include 'sonic/*'
```

Choose one of the [released policies](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/models). Each example evaluates one scene. Remove `--tasks Upper-Body-Manipulation/task3 --num-scenes 1` to run all 720 LocoMan-Base trials. Use `--checkpoint` to evaluate your own weights.

**WB-WAM trained on MuJoCo images**

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/wbwam/wbwam_sonic_six_mujoco_left/checkpoints/state/step_015000/*' \
  --include 'models/wbwam/base/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth'
bash eval/run.sh --mujoco wbwam --tasks Upper-Body-Manipulation/task3 --num-scenes 1
```

**GR00T N1.7 trained on MuJoCo images**

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/gr00t/checkpoint-70000/*' --include 'models/gr00t/Cosmos-Reason2-2B/*'
bash eval/run.sh --mujoco gr00t --tasks Upper-Body-Manipulation/task3 --num-scenes 1
```

The model-specific scripts remain available. In `eval/sync_eval_mujoco_wbwam/` and `eval/sync_eval_mujoco_gr00t/`, `run_gs.sh all` runs Isaac Sim and `run.sh all` runs MuJoCo. Pass `--checkpoint` explicitly when using those scripts with your own weights.

## Evaluation settings and results

Both policies start from the mean of the densest group of standing first frames in the six-category demonstrations, calibrated under SONIC in MuJoCo. The reset preserves each scene's horizontal position and heading. Each trial runs 0.4 seconds of SONIC standing control before the first policy observation and the start of the task clock. Use `--initial-pose xml --settle-seconds 0` to reproduce a direct XML start.

The calibrated stance ships with the evaluator. To regenerate it, run `eval/.venv/bin/python -m eval.sync_eval_mujoco.build_standing_pose <six-category-demonstration-root>` from the repository root.

Batch runs update `report.md`, `summary.csv` and `summary.json` in the evaluator's `results/all/<checkpoint>_<timestamp>/` directory. Each long-horizon trial scores the fraction of subtasks observed in instruction order. Every subtask has equal weight, earned credit persists, and completing every subtask counts as a full success. Each scene's `result.json` records subtask names and completion times.

The following 11 tasks allow re-grasping and repositioning throughout the trial. **The object must be on target at the deadline and in at least 10 of the final 15 control frames (0.3 seconds).** The 10 frames include the deadline and need not be consecutive. Each frame uses the existing geometric criteria without additional release, speed or sustained contact requirements.

- `Bimanual-Coordination` tasks 3, 5 and 6
- `Postural-Adaptation` tasks 1, 2, 3, 5 and 6
- `Upper-Body-Manipulation` tasks 4 and 6
- `Whole-Body-Coordination` task 6

In `result.json`, `criteria.on_target` records the final position check and `criteria.placement_matches` counts the matching frames. Offline rescoring marks older recordings that ended before the deadline as `incomplete` and excludes them from the success rate. Rerun the policy for those trials to obtain a result.

Add `--dry-run` to either batch command to check the effective time limits. For `Whole-Body-Coordination/task2`, the [released configuration](https://huggingface.co/datasets/Zhutengjie/LocoMan/blob/377fa5782ca769faf53ee9c7a753e225395c9df7/data/eval_tasks_six_categories/eval_timeouts.json) sets a 22-second baseline, giving **44 seconds** per attempt. The dataset [build script](eval/sync_eval_mujoco/build_six_categories.py) sets a 40-second baseline, giving **80 seconds**.

The evaluation instruction for `Whole-Body-Coordination/task2` is “Pick up the hourglass from the workbench, put it in the bottom drawer, then close the drawer.” Both evaluators apply this correction automatically to older downloads. The training annotations stay unchanged. WB-WAM uses the matching text embedding supplied through Git LFS.

Placing the hourglass in the bottom drawer earns 0.5. When the drawer is within 10 cm of fully closed (inclusive) with the hourglass still inside, the score reaches 1.0. The scorer uses only the positions of the hourglass and drawer. Agents may not read these ground-truth positions.

Pass the saved episode directory containing `model.mjb` and `trajectory.npz` to export first-person, third-person and side-by-side videos using the evaluation environment.

```bash
bash eval/visualize.sh /path/to/saved/episode
```

## Replay a demonstration

Both replay modes restore the recorded robot and object poses from CSV and use the calibrated left head camera, `head_camera_left`. Download a task with its scene snapshots from the 36-task replay collection. The following example uses the top-drawer task.

```bash
bash eval/setup_env.sh --sim-only
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'data/raw_trajectories/Upper-Body-Manipulation/task3/*'
```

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
