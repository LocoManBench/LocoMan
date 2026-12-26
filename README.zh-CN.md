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
</p>

<p align="center">
  <a href="./teaser.pdf"><img src="./assets/teaser.png" width="100%" alt="LocoMan paper overview showing humanoid tasks, the evaluation leaderboard, motion diversity and zero-shot transfer to a real robot."></a>
</p>

## 项目简介

LocoMan 是一个面向人形机器人全身移动操作的数据集与评测基准，研究机器人如何协调行走、姿态调整和物体操作。项目涵盖**六大类、121 个任务**。[50 Hz CSV 轨迹集](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/data/LocoMan_all)包含全部 121 个任务的 14,573 条录制。其中 **36 个任务**还提供可回放的场景快照、第一视角视频和自动评分脚本。

**训练和评测默认使用 Isaac Sim 渲染的图像。** GR00T N1.7 和 WB-WAM 训练时读取已录制的左目 RGB、机器人状态、SONIC 动作和语言指令。评测时，Isaac Sim 将机器人和任务物体渲染到三维高斯泼溅（3DGS）背景中。两种评测模式都由 MuJoCo 负责物理仿真，并通过 SONIC 1.1 控制器执行动作。

[评测榜单](#评测榜单) · [RUA 评测规则](#rua-评测规则) · [数据下载](#数据下载与目录结构) · [训练](#训练) · [Isaac Sim 评测](#isaac-sim-评测) · [MuJoCo 评测](#mujoco-评测) · [轨迹回放](#原始轨迹回放)

| LeRobot v2.1 训练集 | 任务数 | 轨迹数 | 总帧数（50 Hz） |
| --- | ---: | ---: | ---: |
| Isaac Sim + 3DGS（默认） | 36 | 18,000 | 10,860,688 |
| MuJoCo | 36 | 4,549 | 2,574,111 |

Isaac Sim 训练集每个任务包含 500 条轨迹，部分轨迹来自同一条原始录制在不同背景下的渲染。

## 评测榜单

我们将按任务范围分别维护两张榜单，记录各策略的评测成绩。

| 榜单 | 任务范围 | 评测状态 |
| --- | --- | --- |
| **LocoMan-Base** | 已发布的 36 个基准任务，覆盖全部六大类别 | 已开放评测 |
| **LocoMan-All** | 数据集中的全部 121 个任务 | **Coming Soon** |

下文的 [Isaac Sim 评测](#isaac-sim-评测)和 [MuJoCo 评测](#mujoco-评测)目前均对应 **LocoMan-Base**。两种模式下，每个任务使用相同的 20 个初始场景。按每个场景尝试 1 次计算，**每个策略共评测 720 场**。全部 121 个任务的 CSV 轨迹已可下载，LocoMan-All 评测将于后续开放。

### RUA 评测规则

- 每次尝试的总时限为 `eval_timeouts.json` 中对应任务基准值的 **2 倍**。预热结束后按仿真时间计时，所有子任务共用这一时限。超时未完成任务计为一次失败。
- 我们将分别统计 **1 次、2 次和 3 次尝试内的成功率**。对每个初始场景，Agent 在规定次数内至少成功完成一次整个任务，该场景就算成功。成功率为成功场景数占全部评测场景数的比例。
- Agent 可以读取**人类示范**，自主总结并复用技能（skills）。评测期间禁止人工介入（human-in-the-loop），也不得由人工针对每个任务编写或调试成套提示词。
- Agent 的观测仅限于**机器人本体感知信息、机器人根节点（robot root）的全局定位信息、第一视角 RGB 图像和深度图**。评测期间禁止从评测集、仿真器或评分器读取物体位置真值、碰撞箱等特权信息。

## 最新进展

- **2026 年 12 月 16 日** — 发布[全部 121 个任务的 CSV 轨迹](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/data/LocoMan_all)，以及使用 Isaac Sim 图像训练的 [WB-WAM 第 15,000 步权重](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/models/wbwam/wbwam_sonic_six_isaacsim_left/checkpoints/state/step_015000)。
- **2026 年 12 月 14 日** — 发布 18,000 条 Isaac Sim 训练轨迹、65 个 GS 背景及配套的 HDR 环境光。[Isaac Sim 评测](#isaac-sim-评测)支持同步读取双目 RGB 和左目深度图。
- **2026 年 12 月** — 发布 36 个任务的[可回放演示](#原始轨迹回放)、MuJoCo 训练图像和 [MuJoCo 评测代码](#mujoco-评测)。

后续计划将渲染训练集和 Isaac Sim 评测扩展到全部 121 个任务。

## 数据下载与目录结构

安装 Git LFS，克隆代码，之后在仓库根目录执行命令。数据、场景资产和模型权重统一从 [Hugging Face](https://huggingface.co/datasets/Zhutengjie/LocoMan) 下载。Git LFS 用于获取 WB-WAM 预先计算的任务文本嵌入。

```bash
git clone https://github.com/LocoManBench/LocoMan.git
cd LocoMan
git lfs install --local
git lfs pull --include="eval/sync_eval_mujoco_wbwam/text_embeddings/*.pt"
python -m pip install -U huggingface_hub
```

**按用途下载即可。** 想直接测试已发布的 WB-WAM 权重，请跳到 [Isaac Sim 评测](#isaac-sim-评测)。需要微调模型，请看[训练](#训练)。两个章节都提供了按需下载命令，均无需下载完整的 CSV 轨迹集。

<details>
<summary>LocoMan-Base（36 个任务），包含两套训练数据、评测资产和模型权重</summary>

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include '*/*' --exclude 'data/LocoMan_all/*'
(cd models && sha256sum -c SHA256SUMS)
```

完整下载后，可跳过训练、评测和回放章节中的各条 `hf download` 命令。

</details>

<details>
<summary>全部 121 个任务的 CSV 轨迹（206.37 GB）</summary>

这批数据共 7,737,166 帧，采样频率为 50 Hz，包含[任务清单](https://huggingface.co/datasets/Zhutengjie/LocoMan/blob/main/data/LocoMan_all/task_manifest.json)和校验文件。场景快照和视频由 36 任务基准单独提供。

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . --include 'data/LocoMan_all/*'
(cd data/LocoMan_all && sha256sum -c SHA256SUMS)
```

</details>

```text
LocoMan/
├── data/
│   ├── sonic_six_isaacsim_left/   # 默认左目训练集
│   ├── isaacsim_gs/               # G1 USD 模型、65 个 USDZ 背景及配套 HDR
│   ├── eval_tasks_six_categories/ # 36 个任务，每个任务 20 个初始场景
│   ├── sonic_six_mujoco_left/     # 可选的 MuJoCo 训练集
│   ├── raw_trajectories/          # 36 个任务的原始轨迹和场景快照
│   └── LocoMan_all/               # 全部 121 个任务的 CSV 轨迹
├── mujoco/                        # 共用的物理模型与场景资产
├── sonic/                         # SONIC 控制器及许可证
├── models/                        # GR00T 和 WB-WAM 权重
├── train/                         # 训练启动脚本与源码
├── eval/                          # 评测、评分和回放
└── setup_env.sh
```

CSV 任务清单使用 1 至 121 的全局编号。评测基准在每个类别内从 `task1` 重新编号，请使用包含类别的完整任务名，例如 `Upper-Body-Manipulation/task3`。两套训练集都在 `meta/episodes.jsonl` 中用 `task_id` 和 `source_recording` 关联任务与原始录制。由于两个任务共用一条指令，36 个任务共对应 35 条语言指令。

## 环境安装

建议使用 x86-64 架构的 Ubuntu 22.04 或 24.04 服务器，安装兼容 CUDA 12.8 的 NVIDIA 驱动。训练和推理需要支持 BF16 的 GPU，Isaac Sim 渲染还需要支持 Vulkan 的 RTX 显卡。安装脚本会创建 Python 环境，缺少系统包时会调用 `sudo`。多机训练时，每个节点都要安装环境。

| 用途 | 安装命令 |
| --- | --- |
| 训练和两种评测模式 | `bash setup_env.sh` |
| 仅训练 | `bash train/setup_env.sh` |
| Isaac Sim 评测，含策略服务 | `bash eval/setup_isaacsim.sh` |
| 仅 MuJoCo 评测 | `bash eval/setup_env.sh` |
| 训练和 MuJoCo 评测 | `bash setup_env.sh --mujoco` |
| 仅回放和导出视频 | `bash eval/setup_env.sh --sim-only` |

按需选择一种安装方式。后续章节会列出分步安装命令，已有对应环境时可以跳过。启动 Isaac Sim 前请阅读[渲染环境设置](#isaac-sim-评测)。

## 训练

### Isaac Sim 训练数据（默认）

两个训练脚本默认读取 `data/sonic_six_isaacsim_left`（101.0 GB）。视频已包含渲染好的左目图像，训练时无需安装 Isaac Sim 或下载 GS 场景。

```bash
bash train/setup_env.sh
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'data/sonic_six_isaacsim_left/*'
```

选择一种策略进行训练。脚本默认使用全部可见 GPU，批量大小按单张 GPU 计算。Slurm 和 DLC 多机任务需要共享数据、模型和输出目录。首次使用时登录个人 SwanLab 账号，或设置 `SWANLAB_MODE=offline` 在本地记录日志。

**WB-WAM** 使用 Wan 基础模型和 WB-WAM 预训练权重。为兼容已有命令，启动脚本保留了原文件名。默认输出目录为 `results/training/wbwam_sonic_six_isaacsim_left/`。

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/wbwam/base/*' --include 'models/wbwam/pretrain/*'
bash train/launcher_wbwam_mujoco.sh --check-data
BATCH_PER_GPU=1 bash train/launcher_wbwam_mujoco.sh
```

**GR00T N1.7** 使用 GR00T-N1.7-3B 和 Cosmos-Reason2-2B。默认输出目录为 `results/training/gr00t_n17_g1_sonic_six_isaacsim_left/`。

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/gr00t/GR00T-N1.7-3B/*' --include 'models/gr00t/Cosmos-Reason2-2B/*'
bash train/launcher_gr00t_n17_dlc.sh --batch-size 4
```

<details>
<summary>从原始模型仓库补齐缺少的初始化权重</summary>

请使用已获得相应模型访问权限的 Hugging Face 账号，按所选策略运行对应脚本。

```bash
train/.venv-gr00t/bin/python train/scripts/download_gr00t_n17.py
train/.venv-wbwam/bin/python train/repo/WB-WAM-Official/training/scripts/download_sonic_assets.py \
  --output models/wbwam
```

</details>

### MuJoCo 训练数据（可选）

沿用上面的训练环境和初始化权重，下载 MuJoCo 视频后选择一个模型启动训练。输出目录默认以 `sonic_six_mujoco_left` 结尾，方便与 Isaac Sim 训练结果区分。

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . --include 'data/sonic_six_mujoco_left/*'

# WB-WAM
DATASET_PATH=data/sonic_six_mujoco_left BATCH_PER_GPU=1 bash train/launcher_wbwam_mujoco.sh

# GR00T N1.7
bash train/launcher_gr00t_n17_dlc.sh --dataset-path data/sonic_six_mujoco_left --batch-size 4
```

如需指定其他输出目录，WB-WAM 使用 `OUTPUT_DIR`，GR00T 使用 `--output-dir`。

<a id="策略推理与评测"></a>
<a id="isaac-sim-与-3dgs-第一视角评测"></a>

## Isaac Sim 评测

`bash eval/run.sh` 默认使用 Isaac Sim 和 3DGS 评测 WB-WAM。独立的 Isaac Sim 进程以 50 Hz 接收机器人和物体的位姿，策略在每个动作块开始时读取标定后的左目图像。评测使用下方的固定场景和控制器资产，无需下载两套 LeRobot 训练集。

### 安装环境和下载评测资产

请先阅读 [NVIDIA Omniverse 许可协议](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)。如果同意，请在每次启动 Kit 的终端中设置 `OMNI_KIT_ACCEPT_EULA=YES`。

```bash
export OMNI_KIT_ACCEPT_EULA=YES
bash eval/setup_isaacsim.sh
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'data/isaacsim_gs/*' --include 'data/eval_tasks_six_categories/*' \
  --include 'mujoco/*' --include 'sonic/*'
```

GS 资产包约 6.3 GB，包含 G1 模型、背景和 HDR 环境光。`mujoco/` 和 `sonic/` 提供两种评测模式共用的物理模型及控制器。

脚本安装评测环境，并在 `.tools/isaacsim/` 下创建独立的 Python 3.12 渲染环境，使用 [Isaac Sim 6.0.0.1](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_python.html) 和固定版本的 Isaac Lab 2.3.2，自动应用刚体回放所需的兼容补丁。已装好 `eval/setup_env.sh` 的环境时，可加 `--renderer-only` 只装渲染器。只做无权重测试时可加 `--sim-only` 跳过策略服务。需要修改安装位置时，请在安装和评测前设置同一个 `LOCOMAN_ISAAC_RUNTIME`。

### 使用已发布的 WB-WAM 权重

下载在 `sonic_six_isaacsim_left` 上训练的 [WB-WAM 第 15,000 步权重](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/models/wbwam/wbwam_sonic_six_isaacsim_left/checkpoints/state/step_015000)（12.04 GB）和共用的 Wan VAE。两套训练集的归一化统计不同，请将配套的 `config.yaml`、`dataset_stats.json` 与权重放在同一目录。

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/wbwam/wbwam_sonic_six_isaacsim_left/checkpoints/state/step_015000/*' \
  --include 'models/wbwam/base/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth'
```

先检查全部 720 场的背景配对，再在 GPU 0 上评测一场。第一条命令无需启动 Kit。

```bash
bash eval/run.sh --dry-run
bash eval/run.sh --gpus 0 --tasks Upper-Body-Manipulation/task3 --num-scenes 1
```

运行以下命令即可完成 LocoMan-Base 的全部 720 场评测。默认使用全部可见 GPU，每张卡一个仿真工作进程，可用 `CUDA_VISIBLE_DEVICES` 限定设备。

```bash
bash eval/run.sh
```

### 使用自己的权重

通过 `--checkpoint` 指定模型。以下示例使用默认训练输出目录，请按实际训练步数修改路径。如需只测试一个场景，可在命令末尾加上 `--tasks Upper-Body-Manipulation/task3 --num-scenes 1`。

```bash
bash eval/run.sh wbwam \
  --checkpoint results/training/wbwam_sonic_six_isaacsim_left/checkpoints/state/step_015000

bash eval/run.sh gr00t \
  --checkpoint results/training/gr00t_n17_g1_sonic_six_isaacsim_left/checkpoint-70000
```

WB-WAM 使用训练状态目录时，请保留同一步数的 `checkpoints/weights/step_XXXXXX.pt` 和训练输出目录下的 `config.yaml`、`dataset_stats.json`。使用独立推理权重时，直接传入 `.pt` 文件，并将配套的两个文件放在旁边。

GR00T 需要微调权重目录和 `models/gr00t/Cosmos-Reason2-2B/`。Isaac Sim 模式默认读取上方的本地 GR00T 训练输出。已发布的 GR00T 权重使用 MuJoCo 图像训练，下载方式见 [MuJoCo 评测](#mujoco-评测)。

### 检查渲染与场景配置

无需模型权重即可用短时站立测试检查相机。每次运行请使用新的输出目录。站立测试通常以 `timeout` 结束，结果不计入正式得分。

```bash
bash eval/sync_eval_mujoco_wbwam/run_gs.sh --smoke-test \
  --task Upper-Body-Manipulation/task3 --scene scene_00 \
  --timeout 0.4 --record-chunks --output results/isaacsim-smoke
```

如果只想安装仿真环境并检查相机，先下载场景和控制器资产，再用 `bash eval/setup_isaacsim.sh --smoke-test results/isaacsim-smoke` 一步完成安装和站立测试。首次启动 Kit 编译着色器可能需要几分钟。

[gs_scenes.json](eval/isaacsim/gs_scenes.json) 固定了各任务的背景顺序、XYZ 位置（米）、XYZ 旋转（度）、曝光、HDR 环境光和相机俯角。283 组场景配置共用 65 对 USDZ 和 HDR。场景编号 `n` 从 `scene_00` 开始，按 `n % len(scenes)` 选择对应配置。切分任务、重试和更换 GPU 均保留相同配对。上例可用 `LOCOMAN_GS_SCENE=0637_841444` 指定该任务允许的背景。可用 `LOCOMAN_GS_ROOT` 修改资产目录。批次的 `gs_scenes.tsv` 和每场的 `result.json` 记录实际配置。

### 读取同步双目 RGB 与深度图

[`GSCamera.render_observation(data)`](eval/sync_eval_mujoco/gs_camera.py) 一次渲染返回包含 `head_camera_left`、`head_camera_right` 和 `depth_head_camera_left` 的字典。双目 RGB 的基线为 0.12 米，深度图与左目对齐。

自定义策略可以读取三个通道，两个内置策略适配器只将左目 RGB 发送给模型服务。评测默认保存第一次观测，加 `--record-chunks` 可将每次策略查询的观测写入 `chunks/*_observation.npz`。评测循环会添加下表中的前两维，分别表示批次和时间。

| 策略观测字段 | NPZ 键名 | 形状与类型 |
| --- | --- | --- |
| `obs["video"]["head_camera_left"]` | `video_head_camera_left` | `(1, 1, 376, 672, 3)`，uint8 RGB |
| `obs["video"]["head_camera_right"]` | `video_head_camera_right` | `(1, 1, 376, 672, 3)`，uint8 RGB |
| `obs["depth"]["head_camera_left"]` | `depth_head_camera_left` | `(1, 1, 376, 672)`，float32，单位为米 |

深度表示沿左目光轴的距离，单位为米。每次观测时，渲染器根据当前相机位姿投影 NuRec 场景中的高斯点，利用累积不透明度估算背景深度。随后结合场景地面，与 G1 和任务物体的 RTX 网格深度比较，按遮挡关系合成最终深度图。背景深度为估计值，在细小物体边缘或反光表面可能有误差。无有效表面或超出 0.01 至 100 米范围的像素记为 0。

背景深度与 RGB 共用同一份 USDZ 资产。已安装旧版渲染器时，运行 `bash eval/setup_isaacsim.sh --renderer-only` 更新依赖即可。训练集的视频仍为左目 RGB。

```python
import numpy as np

with np.load("results/isaacsim-smoke/scene_00/chunks/000000_observation.npz") as obs:
    left = obs["video_head_camera_left"][0, 0]
    right = obs["video_head_camera_right"][0, 0]
    depth_m = obs["depth_head_camera_left"][0, 0]
    valid_depth = depth_m > 0
```

评测时加 `--video` 可导出左目和第三视角视频。若要同时导出 `depth.mp4` 深度视频与 `rgb_depth.mp4` 左目 RGB 和深度对照视频，请保留评测 XML 及对应资产，并回放已保存的轨迹。

```bash
bash eval/sync_eval_mujoco_wbwam/run_gs.sh render results/isaacsim-smoke/scene_00 --depth-video
```

预览视频使用 Turbo 对数色标，近处为红色（0.15 米），远处为紫色（6 米），黑色表示缺失值。定量分析请读取 NPZ 中以米为单位的深度值。

回放沿用 `result.json` 中记录的场景位姿和光照。对于使用 GS 绝对路径的旧结果，渲染器会在发布版配置中查找相同的场景和训练计划，并核对 USDZ 和 HDR 的文件大小。回放会替换该目录中的常规视频，保留原有 NPZ 文件。若要保留原视频，请先复制对应的轨迹目录。

<a id="使用-locoman-发布的权重"></a>

## MuJoCo 评测

在策略名前加上 `--mujoco`，即可使用 MuJoCo 同时进行物理仿真和渲染，并加载对应的 MuJoCo 训练权重。两种模式使用相同的任务、初始姿态和评分规则。如果已经安装 Isaac Sim 评测环境并下载共用资产，可以跳过下面的安装和下载命令。

```bash
bash eval/setup_env.sh
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'data/eval_tasks_six_categories/*' --include 'mujoco/*' --include 'sonic/*'
```

选择一个[已发布的策略](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/main/models)运行。下方各示例评测一场。删除 `--tasks Upper-Body-Manipulation/task3 --num-scenes 1` 即可运行 LocoMan-Base 的全部 720 场评测。使用自己的权重时，加上 `--checkpoint` 和对应路径。

**使用 MuJoCo 图像训练的 WB-WAM**

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/wbwam/wbwam_sonic_six_mujoco_left/checkpoints/state/step_015000/*' \
  --include 'models/wbwam/base/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth'
bash eval/run.sh --mujoco wbwam --tasks Upper-Body-Manipulation/task3 --num-scenes 1
```

**使用 MuJoCo 图像训练的 GR00T N1.7**

```bash
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'models/gr00t/checkpoint-70000/*' --include 'models/gr00t/Cosmos-Reason2-2B/*'
bash eval/run.sh --mujoco gr00t --tasks Upper-Body-Manipulation/task3 --num-scenes 1
```

原有的分模型脚本仍可使用。在 `eval/sync_eval_mujoco_wbwam/` 和 `eval/sync_eval_mujoco_gr00t/` 下，`run_gs.sh all` 使用 Isaac Sim 渲染，`run.sh all` 使用 MuJoCo 渲染。通过这些脚本评测自己的模型时，请显式传入 `--checkpoint`。

## 评测设置与结果

两个模型默认从同一个站姿开始，保留场景的水平位置和朝向。该站姿取六类任务示范首帧中最密集一组的平均姿态，经 SONIC + MuJoCo 校准。每场先运行 0.4 秒站立控制，再获取第一帧策略观测并开始计时。可用 `--initial-pose xml --settle-seconds 0` 复现直接从 XML 起步的设置。

站姿参数随仓库提供。要从原始示范重新标定，可在仓库根目录运行 `eval/.venv/bin/python -m eval.sync_eval_mujoco.build_standing_pose <六类任务目录>`。

批量评测会在对应评测器的 `results/all/<权重名>_<时间戳>/` 下持续更新 `report.md`、`summary.csv` 和 `summary.json`。长程任务单场得分等于按顺序完成的子任务数除以子任务总数。每个子任务等权，已获得的分数保留，全部完成计为完整成功。每场的 `result.json` 记录子任务名称及完成时刻。

以下 11 个任务允许在时限内重新抓取和调整物体。**截止帧必须在位，且最后 0.3 秒的 15 个控制帧中至少有 10 帧在位**。这 10 帧可以不连续，包含截止帧。每帧沿用原有的位置判定，不额外要求松手、静止或持续接触。

- `Bimanual-Coordination` 的 task3、task5、task6
- `Postural-Adaptation` 的 task1、task2、task3、task5、task6
- `Upper-Body-Manipulation` 的 task4、task6
- `Whole-Body-Coordination` 的 task6

`result.json` 中的 `criteria.on_target` 和 `criteria.placement_matches` 分别记录截止帧是否在位和最后 15 帧的命中数。旧版提前终止的轨迹如缺少截止帧，离线重评分会标为 `incomplete` 并排除在成功率统计之外，需重新运行策略才能补齐结果。

两种模式的批量评测命令都可以加 `--dry-run` 查看实际时限。以全身协调任务 `Whole-Body-Coordination/task2` 为例，[发布版配置](https://huggingface.co/datasets/Zhutengjie/LocoMan/blob/377fa5782ca769faf53ee9c7a753e225395c9df7/data/eval_tasks_six_categories/eval_timeouts.json)中的基准值为 22 秒，每次尝试限时 **44 秒**。[数据集构建脚本](eval/sync_eval_mujoco/build_six_categories.py)设置的基准值为 40 秒，对应时限为 **80 秒**。

`Whole-Body-Coordination/task2` 要求拿起工作台上的沙漏，放入底层抽屉，然后关上抽屉。两套评测器都会为旧版数据自动补上关抽屉的要求，训练标注保持不变。WB-WAM 使用 Git LFS 提供的配套文本嵌入。评测时模型收到的指令如下。

> Pick up the hourglass from the workbench, put it in the bottom drawer, then close the drawer.

沙漏进入最下层抽屉得 0.5 分。沙漏仍在抽屉内，且抽屉距完全闭合位置不超过 10 厘米（含 10 厘米）时，得 1 分。评分器只依据沙漏和抽屉的位置判定，Agent 不得直接读取这些位置真值。

将包含 `model.mjb` 和 `trajectory.npz` 的单场轨迹目录传给以下脚本，即可用评测环境导出第一视角、第三视角和双视角并排视频。

```bash
bash eval/visualize.sh /path/to/saved/episode
```

## 原始轨迹回放

两种回放方式都从 CSV 恢复机器人与物体的位姿，并使用标定后的头部左目相机 `head_camera_left`。请从 36 任务回放数据中下载带场景快照的任务目录。下面以打开上层抽屉的任务为例。

```bash
bash eval/setup_env.sh --sim-only
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir . \
  --include 'data/raw_trajectories/Upper-Body-Manipulation/task3/*'
```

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
