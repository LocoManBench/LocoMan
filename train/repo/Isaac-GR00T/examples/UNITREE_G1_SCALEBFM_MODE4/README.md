# GR00T N1.7 / Unitree G1 / ScaleBFM mode 4

上游独立实验记录。LocoMan 的训练入口使用 SONIC 接口。[使用说明](../../../../../README.md#训练)

基于新拉取的官方 `NVIDIA/Isaac-GR00T`（`c56f54128d92f743889b7e4cecfc1ceafd88739e`）和当前 pi05 mode 4 的数据/控制接口。模型、图像处理、连续 state 编码、flow-matching 动作头、优化器和 DeepSpeed 训练使用官方实现。

## DLC 启动

在挂载的 `gr00t_work` 根目录，每个 DLC PyTorch 节点运行一次：

```bash
bash launcher_gr00t_n17_scalebfm_mode4_dlc.sh
```

默认设置：

| 项目 | 默认值 |
| --- | --- |
| 原始数据 | `datasets/scalebfm_0_1_1_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm`（SONIC 0 + SONIC 1.1 合并） |
| 初始化模型 | `models/gr00t-n17-official/GR00T-N1.7-3B` |
| 输出 | `outputs/gr00t_n17_scalebfm_mode4_sonic_0_1_1` |
| 训练范围 | 冻结 vision / LLM，训练官方 projector / action head 等默认可训练模块 |
| batch | 每卡 128，累积 1；16 卡全局 batch 2048 |
| 训练 | BF16，AdamW，LR `1e-4`，cosine，warmup 5%，30,000 steps |
| 保存 | 每 2,000 steps；保留 10 个完整 checkpoint，可恢复优化器 |
| 日志 | 每 10 steps，SwanLab cloud |
| NCCL / Trainer 通信超时 | 3600 秒；`--ddp-timeout-seconds` / `DDP_TIMEOUT_SECONDS` 可覆盖 |
| SwanLab 项目 | `gr00t-n17-g1-scalebfm-mode4-frozen` |

脚本沿用 SONIC DLC 启动器的环境检查、参数和多机启动方式：DLC 的 `WORLD_SIZE/RANK` 表示节点数/节点序号，节点内 GPU 数来自 `NPROC_PER_NODE` 或实际可见 GPU。例如 2 节点 × 8 卡时，有效 batch 为 2048。DLC 提供 `MASTER_ADDR/MASTER_PORT`；可用 `--nnodes`、`--num-gpus` 等显式覆盖。不要在外面再包一层 torchrun。


运行前检查或预览：

```bash
bash launcher_gr00t_n17_scalebfm_mode4_dlc.sh --check-runtime
bash launcher_gr00t_n17_scalebfm_mode4_dlc.sh --prepare-data
bash launcher_gr00t_n17_scalebfm_mode4_dlc.sh --check-data
bash launcher_gr00t_n17_scalebfm_mode4_dlc.sh --dry-run \
  --nnodes 2 --num-gpus 8 --master-addr dlc-master-0
```

恢复时保持数据、训练范围、GPU 数和 batch 配置一致：

```bash
bash launcher_gr00t_n17_scalebfm_mode4_dlc.sh --resume
```

环境仍为 `scripts/setup_gr00t_n17.sh` 安装的官方 Python 3.12 / torch 2.9.0 / transformers 4.57.3，含 SwanLab 0.7.20。DLC 节点需要能访问该解释器及环境、两个本地模型目录和 `repo/Isaac-GR00T/nvidia/Cosmos-Reason2-2B` 别名。没有 FlashAttention 时使用官方 SDPA 回退。

## 输入、动作和坐标系

- 图像：当前时刻左目 RGB 单图。resize、crop、augmentation 和 VLM 编码走官方 processor。
- 模型 state：43 DOF + 3D projected gravity，共 46D。官方分组顺序为左右腿、腰、左右臂、左右手、重力投影，再按官方规格 pad 到 132D。
- `root_pose_world`：额外提供观测时刻 pelvis 的 world `xyz + row-rot6d`。它只作为动作变换参考，不拼入模型 state。
- 动作：40 个连续 50 Hz 目标，每步 47D：五个 body 各 `[xyz(3), rot6d(6)]`，最后是左/右手 close。body 顺序为 `pelvis`、`left_ankle_roll_link`、`right_ankle_roll_link`、`left_wrist_yaw_link`、`right_wrist_yaw_link`。
- 数据里 body 已是 `t+1` 目标、手是 action 当前行；loader 的 offset 为 `0..39`，不会再平移一帧。每帧都可以作为观测，episode 尾部重复最后目标并屏蔽补齐部分的动作损失。
- 五个 body 共享观测时刻参考系：原点 `[pelvis.x, pelvis.y, 0]`，yaw 为 `atan2(R10,R00)`，忽略 pelvis 的高度、roll 和 pitch。整个 H40 都使用这个固定参考系。
- rot6d 表示 link-to-world 旋转矩阵前两行，按行展开。使用官方 `EndEffectorPose` / `EndEffectorActionChunk` 完成相对/绝对位姿变换；推理结果恢复至 world 后再交给 ScaleBFM。
- 双手通过官方连续动作处理训练，输出反归一化后按 `>=0.5` 转为 0/1。

这里注册官方 `NEW_EMBODIMENT`（默认 projector ID 10），checkpoint 包含 mode 4 modality、heading 参考系和归一化统计。与 SONIC 的 66D motion-token checkpoint 分开保存。

## 数据准备和官方管线扩展

启动器在原始数据下建立 `gr00t_n17_mode4/` 元数据视图，软链接 `data/` 和 `videos/`，不改写源 parquet/video。保留实际 episode IDs，支持过滤后的不连续编号。原始 `meta/` 不修改。

视图准备及统计校验均在 torchrun 前执行；`--prepare-data` 可单独执行且不需要 GPU、模型或 SwanLab 凭据。
检查包含 4 组绝对统计和 5 个 body 的 H40 × 9 相对统计，校验维度、有限性、分位数和官方缓存指纹。
多节点准备共享文件锁；内容相同的元数据不重复改写，更新采用 flush/fsync 后原子替换。

DLC 固定启用 `--require-cached-stats`。DatasetFactory 在进程组内再次只读校验缓存，跳过绝对和相对统计生成函数。
即使启动前准备完成后缓存又被删除、损坏或指纹失效，也会明确报错并将 rank 0 的错误传给其他 rank，
不会自动转入全量 parquet 扫描。源相对统计缺失或损坏时，应先修复源数据的统计文件。
通信超时为 3600 秒，直接传给 NCCL 初始化并同步给 Trainer，覆盖数据初始化期间的 rank 等待。

复用数据目录的 `meta/relative_stats_heading_h40.json`：每个 body 的 H40 `mean/std/q01/q99`。原有 `scalebfm_1` 的统计来自过滤前的数据；下述 SONIC 新转换数据分别重新拟合统计。原始 sampling/projection 信息和源 metadata SHA256 记录在视图及输出目录中。没有把分位数冒充真实 min/max，也不会在每次训练启动时全量扫描数百万帧。原始低维统计经过维度、有限性和 schema 校验后建立官方缓存指纹。

官方管线的少量扩展是：支持不进入 state 向量的动作参考 pose、`xy_heading` 参考系、relative actions 使用 `--use-percentiles` 时选择 q01/q99、quantile-only relative stats 合并，以及可选 episode 尾部 loss mask。模型结构、flow loss 和训练循环保持官方实现。没有相对统计 extrema 时，禁用 percentile normalization 会明确报错。

### SONIC 0 与 SONIC 1.1 的 CSV 转换

`scripts/convert_sonic_csv_to_scalebfm_mode4.py` 从原始 50 Hz CSV 和每条录制的模型快照计算五个 body 的 FK；逐帧核对 CSV 与源 parquet 的关节、root 四元数及手部命令，然后生成上述 mode 4 格式。

| 来源（`data/sonic_all/` 下） | 输出（`datasets/` 下） | Episodes | Frames |
| --- | --- | ---: | ---: |
| `sonic_0/lerobot_mujoco` | `scalebfm_0_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm` | 3,851 | 2,420,637 |
| `sonic_1_1/lerobot_mujoco` | `scalebfm_1_1_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm` | 10,658 | 5,203,711 |

默认 CSV 根目录为 `data/sonic_data_50hz_tasks_only/sonic_data_50hz`。生成轨迹缺失的共享机器人 XML 从 `--robot-assets` 指定目录读取，SHA256 必须与快照引用的文件名一致。当前转换环境为 `venvs/scalebfm-convert`，使用 MuJoCo 3.5.0；不修改训练环境。

在工作区根目录复现转换（目标已存在时会拒绝覆盖；恢复未完成的 `.partial` 输出时加 `--resume`）：

```bash
for sonic_group in 0 1_1; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    venvs/scalebfm-convert/bin/python -u scripts/convert_sonic_csv_to_scalebfm_mode4.py \
    --source "data/sonic_all/sonic_${sonic_group}/lerobot_mujoco" \
    --output "datasets/scalebfm_${sonic_group}_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm" \
    --workers 16 || break
done
```

转换保留原 episode 边界、语言、帧数与手部命令，视频通过相对软链接复用，需保留 `data/sonic_all/` 的源目录。新列的 min/max/mean/std 遍历全部帧汇总；q01/q99 与 H40 heading 统计分别按 seed 42 均匀抽样 65,536 帧，补齐的目标不计入 H40 统计。每条轨迹的核对结果保存在 `meta/conversion_episodes/`，汇总及原始仿真 reset 位置保存在 `meta/sonic_csv_mode4_conversion.json`；原始 reset 没有被过滤或切段。

### 合并为单个 ScaleBFM 训练数据集

两组转换结果合并到 `datasets/scalebfm_0_1_1_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm`，共 **14,509 episodes / 7,624,348 frames / 76 个语言任务**，作为 mode 4 启动器的默认数据。

合并保留每条原始轨迹及其动作，只重编号 `episode_index`、全局 `index` 和 `task_index`。SONIC 0 对应 episode `0..3850`，SONIC 1.1 对应 `3851..14508`；内容相同的语言任务共用 task ID，不同来源的原始 task 名保留命名空间。视频和相机标定通过相对软链接复用原文件，需保留 `data/sonic_all/`。

所有数值列的 min/max/mean/std 从合并后的全部帧重新计算；q01/q99 和 H40 heading 统计在合并后的帧分布中均匀抽取 65,536 帧，seed 42。每个输出 parquet 都回读核对，轨迹边界和尾部 mask 保持原样。

复现合并使用以下命令；现有正式目录会拒绝覆盖，重新生成时指定新的 `--output`，恢复未完成的 `.partial` 目录时加 `--resume`：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  venvs/scalebfm-convert/bin/python -u scripts/merge_scalebfm_mode4.py \
  --source sonic_0=datasets/scalebfm_0_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm \
  --source sonic_1_1=datasets/scalebfm_1_1_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm \
  --output datasets/scalebfm_0_1_1_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm \
  --workers 16
```

`meta/scalebfm_merge.json` 记录来源、统计方式及 reset 位置，`meta/merge_episode_map.jsonl` 提供新旧 episode 的对应关系。直接使用默认合并数据：

```bash
# 建立原生 GR00T 视图并校验统计；不启动训练。
bash launcher_gr00t_n17_scalebfm_mode4_dlc.sh --prepare-data
bash launcher_gr00t_n17_scalebfm_mode4_dlc.sh --check-data

# 开始训练。
bash launcher_gr00t_n17_scalebfm_mode4_dlc.sh
```

## 推理接口

在仓库根目录设置路径后，使用训练输出或 checkpoint：

```python
import sys
sys.path[:0] = [
    "repo/Isaac-GR00T",
    "repo/Isaac-GR00T/examples/UNITREE_G1_SCALEBFM_MODE4",
]
from g1_scalebfm_io import G1ScaleBFMPolicy, bfm_chunk_targets

policy = G1ScaleBFMPolicy("outputs/gr00t_n17_scalebfm_mode4_sonic_0_1_1")
result = policy.infer({
    "image": left_rgb,              # uint8 [H,W,3]
    "state": state46,               # 未归一化，按上面的 pi05 分组顺序
    "prompt": instruction,
    "root_pose_world": root_pose9,  # xyz + row-rot6d；也支持 [x,y,yaw]
    "query_frame": frame_id,        # 可选
})
world = result["actions_world"]     # [40,47]，手已转为 0/1
targets = bfm_chunk_targets(world)
# targets: control_mode=4, body_names,
# body_positions[40,5,3], body_quaternions_wxyz[40,5,4],
# left_hand_close[40,1], right_hand_close[40,1]
```

`predict(left_rgb, raw_joints43, gravity3, instruction, root_pose9)` 则接收原始 `observation.state` 顺序的 43 关节。`infer` 和 pi05 一样返回 `actions_world`、`query_heading_anchor`、可选 `query_frame` 和耗时。恢复 world 坐标使用发起该次预测时捕获的 anchor；后续执行不得换用更新后的 pelvis 参考系重新转换这段结果。

该适配提供模型到 ScaleBFM 的数据接口，控制器的调度、重规划频率仍由调用方决定。

## 验证

`--check-data` 检查真实 episode 的首帧、中间帧、最后一帧，验证 46D 模型 state、额外 anchor、47D/H40、尾部 mask、binary hands 和 wxyz 单位四元数。`tests/test_gr00t_n17_scalebfm_mode4.py` 将官方 pose 运算与当前 pi05 源码中的纯几何函数直接对比，并检查统计缓存、辅助 state、checkpoint 配置序列化与 DLC 参数。

2026-11-13 合并数据验证：

- 全量合并及统计耗时约 4 分钟；14,509 个 parquet 全部回读一致，仅三个索引列重编号。
- 小样本的全部 15 个数值列统计与直接计算结果一致；正式数据的来源衔接处、生成轨迹和最后一帧通过 pi05 检查。
- GR00T 原生 processor 检查通过，覆盖合并后的 episode 3850、3851、14508，验证 state/action 维度、视频、尾部 mask 和手部解码。
- 默认 launcher 的 `--prepare-data` 和默认路径测试通过；汇总报告：`outputs/sonic_mode4_merge_20261113/merge_report.json`。

2026-11-13 SONIC 0 / 1.1 全量转换验证：

- 两组共 14,509 episodes / 7,624,348 frames，转换及统计并行耗时约 19 分钟，连同读取验证约 22 分钟。
- 全部 CSV 与源 parquet 逐帧对齐检查通过，全部新 parquet 回读一致；源 metadata、episode、语言任务和视频保持原样。
- 16 条与旧 mode 4 数据重合的轨迹、共 11,831 帧，动作、root pose、关节状态最大绝对误差均为 0。
- 23 项 mode 4 接口测试通过。双数据集 `--prepare-data` 验证通过，无需重新扫描 parquet 计算统计。
- 正式数据通过 GR00T 原生 processor 与 pi05 读取检查，覆盖录制及生成轨迹、末帧 mask、二值手部与 world/heading 往返变换；未启动训练。
- 保留源数据中含仿真 reset 的 17 条 SONIC 0 和 76 条 SONIC 1.1 轨迹，具体位置列在各数据集转换报告中。
- 汇总报告：`outputs/sonic_mode4_conversion_20261113/conversion_report.json`；同目录保存转换日志、读取检查和训练命令预览。

2026-11-03 DLC 统计初始化加固验证：

- 68 项相关测试通过，涵盖启动参数、缓存校验、并发准备、缺失/损坏/过期相对统计，以及 SONIC 回归。
- 本机双 H20 对完整 mode 4 数据集（8,331 episodes / 4,260,717 frames）运行官方 DatasetFactory 和 processor 初始化，两个 rank 分别耗时 1.157 / 1.189 秒，生成 4,161 个 shard。
- 初始化阶段 parquet 读取与统计重算调用均为 0；46D state、47D action、5 组 H40 × 9 相对统计通过检查，源元数据及统计原值保持一致。
- NCCL 实际超时为 3600 秒，scalar all-reduce 成功。对独立缓存副本注入过期相对统计指纹后，两个 rank 分别在 0.232 / 0.224 秒收到错误，无统计扫描或同步卡住。
- 报告：`outputs/gr00t_n17_checks/mode4_full_dataset_startup_rank{0,1}.json`；日志：`cache/gr00t-n17-mode4-full-startup.log`、`cache/gr00t-n17-mode4-startup-tests.log`。验证覆盖数据初始化与故障传播，16 卡 DLC 跨机训练仍需实际提交。

2026-11-03 验证结果：

- 122 项相关测试通过，包括已有 SONIC launcher、SwanLab、官方 pose/统计/loader 回归测试。
- 本机 2 张 H20，每卡 batch 128，原始数据前 2 个 episode（1,219 帧）的短训练完成 2 steps；loss 为 `1.3945`、`1.3867`，梯度有限，完整 checkpoint 和最终模型保存成功。
- 从 `outputs/gr00t_n17_checks/mode4_native_verified/checkpoint-2` 重新加载并采样，输出 `actions_world[40,47]`、`body_positions[40,5,3]`、`body_quaternions_wxyz[40,5,4]` 和二值双手。

报告位于 `outputs/gr00t_n17_checks/mode4_checkpoint_inference.json` 和 `mode4_verification.json`；测试日志为 `cache/gr00t-n17-mode4-final-tests.log`。16 张 A100 80GB 的完整多机训练尚未实跑，需要在 DLC 上运行。短训练用于验证训练与推理链路，不代表策略已收敛。
