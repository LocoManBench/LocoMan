# G1 SONIC：左目、43 DOF + 重力投影、64D token + 双手开闭

基于重新克隆的 [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)，提交
`c56f54128d92f743889b7e4cecfc1ceafd88739e`。仅使用官方 N1.7 实现与
工作区 `launcher_pi05_full.sh` 对应的数据字段约定。

`g1_sonic_config.py` 复制官方 `UNITREE_G1_SONIC` 模态配置，仅修改相机和两个手部动作的字段名。
模型、图像处理、state 编码、归一化、flow matching 动作头、损失、数据加载器和 Trainer 均为官方实现。
不使用 pi05 的图像变换、state 文本编码或 checkpoint 统计量。

| 模态 | 数据字段 | 形状（单样本） |
| --- | --- | --- |
| 图像 | `observation.images.head_camera_left` | 当前时刻一张原始 RGB 图像 |
| State | 左腿 6、右腿 6、腰 3、左臂 7、右臂 7、左手 7、右手 7 | 43 DOF |
| 重力 | `observation.projected_gravity` | 3 |
| 语言 | `annotation.human.task_description`，由 `task_index` 映射 | 一条任务指令 |
| 动作 | `action.motion_token` | 40 × 64 |
| 左手 | `action.left_hand_close` | 40 × 1，0=开、1=闭 |
| 右手 | `action.right_hand_close` | 40 × 1，0=开、1=闭 |

底层 parquet 的 `observation.state` 顺序中，左手位于 `[22:29]`，右臂位于 `[29:36]`。
官方 loader 根据 `meta/modality.json` 分组读取；`g1_io.make_observation` 使用同一切片。
官方 processor 在内部将 46D state 和 66D action 补到基模的 132D，动作损失 mask 只保留前 66 维。
动作均为 absolute（SONIC token 不做 state 差分），时间索引为 `0..39`，保留官方 G1 projector ID 11。
统计量由官方数据流程从当前数据集读取/计算，随训练 checkpoint 保存。

手部标签直接以 0/1 进入官方连续动作训练流程，采用官方动作归一化与反归一化。
`G1SonicPolicy` 先调用官方 `Gr00tPolicy` 完成推理和解码，再以 0.5 为阈值输出两个 0/1 值。
输出数组的顺序为 `[motion_token(64), left_hand_close(1), right_hand_close(1)]`。

## 在 LocoMan 训练

在项目根目录执行环境安装和训练。默认读取 `data/sonic_six_isaacsim_left` 中的左目视频。启动器按官方配置冻结视觉主干和 LLM，训练 projector 和动作头。图像增广使用 color jitter，state dropout 为 0.2，使用百分位归一化、BF16 和余弦学习率。多卡训练使用 DeepSpeed ZeRO-2。

```bash
bash train/setup_env.sh
bash train/launcher_gr00t_n17_dlc.sh --batch-size 4
```

默认输出到 `results/training/gr00t_n17_g1_sonic_six_isaacsim_left/`。使用 MuJoCo 视频训练时，加上 `--dataset-path data/sonic_six_mujoco_left`。可用 `--output-dir` 指定输出目录。

缺少的数据统计在 torchrun 前按官方格式准备。基础模型为 `models/gr00t/GR00T-N1.7-3B` 和 `models/gr00t/Cosmos-Reason2-2B`。分布式启动、SwanLab 个人首次登录和断点恢复见项目说明。[训练说明](../../../../../README.md#训练)

推理示例（从 `train/repo/Isaac-GR00T/` 运行）：

```python
from examples.UNITREE_G1_SONIC.g1_io import G1SonicPolicy

policy = G1SonicPolicy("/absolute/path/to/checkpoint-1000", device="cuda:0")
# left_rgb: H×W×3 uint8 RGB；joint_positions: parquet 原始顺序的 43D；gravity: 3D。
actions = policy.predict(left_rgb, joint_positions, gravity, "pick up the object")
assert actions.shape == (40, 66)
# actions[:, :64] -> SONIC；actions[:, 64:66] -> 左/右手 0/1。
```

本机验证（2026-11-03）：

- 官方 GR00T / Cosmos 共 42 个文件完成大小与权重 SHA256 校验。
- 28 项输入输出、官方 processor 和 action horizon 测试通过。
- 真实左目视频样本通过官方数据读取、归一化、动作解码检查；真实预训练权重的 forward/backward 和采样通过。
- 两张 H20 使用原生 Trainer / DeepSpeed 完成 1 步全量训练，3,144,016,000 个参数全部可训练，训练 loss 为 1.4453125。
- 保存后的 checkpoint 经 `G1SonicPolicy` 回载，输出为 `40 × 66` float32，手部取值为 0/1。
- DLC 启动器与 SwanLab 回调通过 20 项测试，覆盖 2 节点 × 8 卡的参数换算、官方 CLI 解析、
  梯度累积、路径、错误参数、rank 0 上报、新建实验与凭据隔离。
- 使用 pi05 共享凭据完成 SwanLab 云端上传验证，项目为 `gr00t-n17-g1-sonic-frozen`。
  `outputs/gr00t_n17_checks/swanlab_upload_check/swanlab_run.json` 保存验证实验链接；
  该实验仅上传集成检查指标，未运行模型训练。
- 两张 H20 使用冻结入口完成真实训练和完整 checkpoint 保存（每卡 batch 8、梯度累积 2、每卡 2 个数据 worker）。
  逐张量比对确认 backbone 的全部 494 个张量、1,834,664,960 个参数值与官方基模完全相同，动作头权重发生更新。
- 在同一台机器上模拟两个 DLC 节点入口，每组进程使用一张 GPU，成功从 checkpoint-1 恢复至第 2 步，
  并保存含两个优化器分片的 checkpoint-2。该测试验证节点入口与恢复逻辑，未覆盖真实 DLC 跨机器网络。

验证报告位于工作区 `outputs/gr00t_n17_checks/{data,smoke,checkpoint_reload}.json`，
原生训练日志为 `cache/gr00t-n17-native-one-step.log`。
`outputs/gr00t_n17_checks/native_one_step/` 仅用于验证训练、保存和加载链路。
冻结入口的数据和权重验证报告为 `outputs/gr00t_n17_checks/dlc_data-node-0-dataset-0.json`、
`dlc_frozen_weights.json`，训练及恢复产物位于 `outputs/gr00t_n17_checks/dlc_frozen_native/`。
对应日志为 `cache/gr00t-n17-dlc-frozen-step1.log` 与 `cache/gr00t-n17-dlc-frozen-resume-node{0,1}.log`。
每卡 batch 128 的验证报告为 `outputs/gr00t_n17_checks/dlc_batch128_native_memory.json`，
日志为 `cache/gr00t-n17-dlc-batch128-native.log`；显存由 `nvidia-smi` 约每 0.5 秒采样，
记录两张卡的峰值分别为 43679 / 43681 MiB。训练 loss 为 1.3411458333333333，
产物位于 `outputs/gr00t_n17_checks/dlc_batch128_native/`，仅用于容量和训练链路验证。
