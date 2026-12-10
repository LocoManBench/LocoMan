<p align="left">
  <a href="./README.md"><kbd>English</kbd></a> &nbsp; <kbd><strong>简体中文</strong></kbd>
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

- **2026 年 12 月** — 发布了**六个类别共 36 个任务**的原始演示轨迹和 LeRobot 格式的 MuJoCo 第一视角观测，并提供各评测场景的任务成功判定脚本。[下载本次发布的数据](#数据下载与目录结构)

## 待办清单

- ☐ 5. 发布在 Isaac Sim 中渲染的全部数据及配套评测代码。
- ☐ 4. 发布 36 个任务的 Isaac Sim 数据。
- ☐ 3. 发布全部 121 个任务的数据，以及其中 36 个任务的 Isaac Sim 评测代码。
- ✅ 2. 发布 26 个 MuJoCo 任务的策略检查点。
- ✅ 1. 发布 36 个任务的数据及对应的 MuJoCo 评测代码。

## 项目简介

LocoMan 是研究人形机器人如何利用自身全身运动特性进行loco-mani的Dataset和BenchMark，总共涵盖了121个任务，按照对身体运动要求被分成了六大类。本仓库目前提供：

1. **可回放的原始轨迹。** 每条录制都包含一份 MuJoCo 场景快照和一份 CSV 轨迹，记录机器人与物体的运动。场景内置该任务标定好的头部左目相机，可直接回放第一视角。
2. **MuJoCo 渲染的 LeRobot 数据。** LeRobot v2.1 数据集包含 4,549 条轨迹，共 2,574,111 帧，采样频率为 50 Hz。每条轨迹包含第一视角 RGB 图像、机器人状态、SONIC 动作和语言指令。
3. **训练、推理与自动评测。** 仓库提供 GR00T N1.7 和 WB-WAM 在同一数据集上的微调示例。评测时，策略接收 MuJoCo 的当前相机图像和机器人状态，由 SONIC 1.1 控制器执行动作。两个模型在每个任务上使用相同的 20 个固定初始场景，**每个模型共评测 720 场**。

## 数据下载与目录结构

原始数据和训练资源分布在四个目录中，共 62,496 个文件，合计 115.2 GB，可从 Hugging Face 或 Google Drive 下载。从 Hugging Face 下载全部目录时，还会下载两套微调后的推理权重（18.96 GB）。先克隆代码，再从仓库根目录运行后续命令。[Hugging Face 数据集](https://huggingface.co/datasets/Zhutengjie/LocoMan) · [Google Drive](https://drive.google.com/drive/folders/1VSfycQ6iNaoTe6nPKhNxd_BC05ldmFKb?usp=sharing)

```bash
git clone https://github.com/LocoManBench/LocoMan.git
cd LocoMan
```

运行以下命令可从 Hugging Face 下载全部四个目录。

```bash
python -m pip install huggingface_hub
hf download Zhutengjie/LocoMan --repo-type dataset --include '*/*' --local-dir .
```

只下载 LeRobot 数据集时，将筛选参数改为 `--include 'data/sonic_six_mujoco_left/*'`。

如使用 Google Drive，解压后将四个目录放在 `train/` 和 `eval/` 旁边。可运行 `(cd models && sha256sum -c SHA256SUMS)` 校验模型文件。

```text
LocoMan/
├── data/                          # 演示数据与评测场景
│   ├── raw_trajectories/          # 原始轨迹
│   ├── sonic_six_mujoco_left/     # LeRobot 数据
│   └── eval_tasks_six_categories/ # 测试场景
├── mujoco/                        # 机器人与场景资产
├── sonic/                         # SONIC 控制器及许可证
├── models/                        # GR00T 和 WB-WAM 的训练与推理权重
├── train/                         # 训练启动脚本与源码
├── eval/                          # 策略推理、评分、回放与可视化
└── setup_env.sh
```

每个类别都从 `task1` 开始编号。匹配原始录制与评测任务时，请使用包含类别的完整任务名，例如 `Upper-Body-Manipulation/task3`。在 LeRobot 数据集中，`meta/episodes.jsonl` 的 `task_id` 和 `source_recording` 字段记录了每条轨迹对应的任务和原始录制。

## 环境安装

训练与策略推理需要支持 BF16 的 NVIDIA GPU。在 x86-64 架构的 Ubuntu 22.04 或 24.04 服务器上，先安装兼容 CUDA 12.8 的 NVIDIA 驱动，再运行以下命令。安装脚本会创建所需的 Python 环境，遇到缺失的系统包时会调用 `sudo` 安装。多机训练时，每个节点都需要执行环境安装。

```bash
bash setup_env.sh
git lfs install --local
git lfs pull --include="eval/sync_eval_mujoco_wbwam/text_embeddings/*.pt"
```

Git LFS 用于下载 WB-WAM 预先计算的任务文本嵌入。只做训练时可运行 `bash train/setup_env.sh`，只做策略评测时可运行 `bash eval/setup_env.sh`，只需回放和导出视频时可运行 `bash eval/setup_env.sh --sim-only`。各启动脚本会自动选择对应的 Python 环境。在支持图形渲染的 NVIDIA 服务器上，MuJoCo 使用 EGL 进行渲染。

## 原始轨迹回放

两种模式都从 CSV 恢复机器人与物体的位姿，并使用任务标定的第一视角相机 `head_camera_left`。只做回放时，运行 `bash eval/setup_env.sh --sim-only` 即可安装所需环境。

### 在线查看整个任务

在图形桌面或支持 OpenGL 的 X11 转发会话中，将**整个任务目录**传给 `--view`。下面的命令会打开 MuJoCo 窗口，按目录名排序，从第一条轨迹开始播放。

```bash
bash eval/replay_raw.sh data/raw_trajectories/Upper-Body-Manipulation/task3 --view
```

**空格**暂停或继续，**7** 重播当前轨迹，**8** 切到下一条，**Esc** 退出。每条轨迹播完会停在最后一帧，便于查看。

### 离线渲染一条轨迹

在无显示器的服务器上也能导出 MP4。输入目录要具体到一条包含 `data.csv` 和 `model_snapshot/` 的录制。下面的命令导出 `task3` 中的 `20260824_153532_g1_sim`。

```bash
bash eval/replay_raw.sh data/raw_trajectories/Upper-Body-Manipulation/task3/20260824_153532_g1_sim \
  --output results/task3-20260824_153532.mp4
```

默认以 50 FPS 导出完整轨迹。省略 `--output` 时，视频保存在 `results/raw_replay/<类别>/<任务>/<录制目录>/first_person.mp4`。

## 训练

两个训练脚本都读取本次发布的 LeRobot 数据集，batch size 按单张 GPU 计算。训练默认使用全部可见 GPU，支持在 Slurm 和 DLC 的多节点任务中运行。各节点需要共享数据、模型和输出路径。首次运行时使用自己的 SwanLab 账号登录。如需在本地记录日志，可设置 `SWANLAB_MODE=offline`。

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

GR00T 使用 `models/gr00t/GR00T-N1.7-3B` 和 `models/gr00t/Cosmos-Reason2-2B` 初始化。WB-WAM 使用 `models/wbwam/base/` 和 `models/wbwam/pretrain/step_037617.pt`。若下载后仍缺少这些权重，可运行以下脚本补齐。下载受限模型时，请使用已获得访问权限的 Hugging Face 账号。

```bash
train/.venv-gr00t/bin/python train/scripts/download_gr00t_n17.py
train/.venv-wbwam/bin/python train/repo/WB-WAM-Official/training/scripts/download_sonic_assets.py \
  --output models/wbwam
```

## 策略推理与评测

下载评测资源并完成环境安装后，在仓库根目录运行以下命令。两个启动脚本默认使用全部可见 GPU，均支持通过 `CUDA_VISIBLE_DEVICES` 指定可用设备。

### 使用 LocoMan 发布的权重

选择一个模型，即可在 MuJoCo 中测试 `Upper-Body-Manipulation/task3` 的一个场景。如果已经下载了对应权重，直接运行该模型的 `bash` 命令即可。要评测全部 36 个任务（每个任务 20 个场景），删除包含 `--tasks` 和 `--num-scenes` 的那一行。[Hugging Face](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/models) · [ModelScope](https://www.modelscope.ai/models/zhutengjie/LocoMan)

**GR00T N1.7（`checkpoint-70000`）**

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . --include 'models/gr00t/checkpoint-70000/*'
bash eval/sync_eval_mujoco_gr00t/run.sh all \
  --tasks Upper-Body-Manipulation/task3 --num-scenes 1 \
  --checkpoint models/gr00t/checkpoint-70000
```

**WB-WAM（`step_015000`）**

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . --include 'models/wbwam/wbwam_sonic_six_mujoco_left/checkpoints/state/step_015000/*'
bash eval/sync_eval_mujoco_wbwam/run.sh all \
  --tasks Upper-Body-Manipulation/task3 --num-scenes 1 \
  --checkpoint models/wbwam/wbwam_sonic_six_mujoco_left/checkpoints/state/step_015000/step_015000.pt
```

### 使用自己的权重

将对应模型的示例路径替换为自己的 checkpoint 路径，即可运行全量评测。要先测试一个场景，在命令末尾加上 `--tasks Upper-Body-Manipulation/task3 --num-scenes 1`。

```bash
bash eval/sync_eval_mujoco_gr00t/run.sh all \
  --checkpoint "/path/to/gr00t/checkpoint-<step>"

bash eval/sync_eval_mujoco_wbwam/run.sh all \
  --checkpoint "/path/to/wbwam/checkpoints/state/step_XXXXXX"
```

GR00T 使用微调 checkpoint 目录。WB-WAM 使用训练状态目录时，需在训练输出目录中保留同一步数的 `checkpoints/weights/step_XXXXXX.pt`、`config.yaml` 和 `dataset_stats.json`。也可以直接传入独立的 `step_XXXXXX.pt` 文件，将配套的 `config.yaml` 和 `dataset_stats.json` 放在该文件旁。

### 评测设置与结果

两个模型默认从同一个站姿开始，保留场景的水平位置和朝向。该站姿取六类任务示范首帧中最密集一组的平均姿态，经 SONIC + MuJoCo 校准。每场先运行 0.4 秒站立控制，再获取第一帧策略观测并开始计时。可用 `--initial-pose xml --settle-seconds 0` 复现直接从 XML 起步的设置。

站姿参数随仓库提供。要从原始示范重新标定，可在仓库根目录运行 `eval/.venv/bin/python -m eval.sync_eval_mujoco.build_standing_pose <六类任务目录>`。

批量评测会在对应评测器的 `results/all/<权重名>_<时间戳>/` 下持续更新 `report.md`、`summary.csv` 和 `summary.json`。长程任务单场得分等于按顺序完成的子任务数除以子任务总数。每个子任务等权，已获得的分数保留，全部完成计为完整成功。每场的 `result.json` 记录子任务名称及完成时刻。

全身协调 Task2 的时限为 40 秒，从预热结束后开始计时。沙漏进入最下层抽屉得 0.5 分。沙漏仍在抽屉内，且抽屉距完全闭合位置不超过 10 厘米（含 10 厘米）时，得 1 分。判定只读取沙漏和抽屉的位置。

将包含 `model.mjb` 和 `trajectory.npz` 的单场轨迹目录传给以下脚本，即可用评测环境导出第一视角、第三视角和双视角并排视频。

```bash
bash eval/visualize.sh /path/to/saved/episode
```

## 引用

如果在研究中使用了 LocoMan，欢迎引用我们的论文。[arXiv 论文](https://arxiv.org/abs/2612.01678)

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

第三方组件沿用各自的上游许可证。发布包的 `sonic/` 目录包含 SONIC 的许可证和资产声明。[GR00T 许可证](eval/sync_eval_mujoco_gr00t/vendor/LICENSE) · [WB-WAM 许可证](eval/sync_eval_mujoco_wbwam/vendor/WBWAM_LICENSE) · [openpi 许可证](eval/sync_eval_mujoco_wbwam/vendor/OPENPI_LICENSE)

## 反馈

欢迎使用 LocoMan，分享你的策略和评测结果。如果在使用中遇到问题，或对数据和代码有改进建议，欢迎提交 [GitHub Issue](https://github.com/LocoManBench/LocoMan/issues)。
