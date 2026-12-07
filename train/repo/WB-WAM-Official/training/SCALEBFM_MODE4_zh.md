# WB-WAM + ScaleBFM mode 4：DLC 启动

上游独立实验记录。LocoMan 的训练入口使用 SONIC 接口。[使用说明](../../../../README.md#训练)

[English](SCALEBFM_MODE4.md)

在阿里云 DLC **PyTorch 作业启动命令**中填写，每个节点执行一次：

```bash
bash /path/to/upstream-workspace/launcher_wbwam_scalebfm_mode4_dlc.sh
```

所有节点以相同绝对路径挂载完整工作区，包含 `repo/WB-WAM-Official/.venv`、权重、数据、源视频及文本缓存。
复用现有 WB-WAM Python 3.10 / CUDA 12.8 环境，镜像需有 FFmpeg、C/C++ 编译器和 Python 开发头文件，
详见[环境说明](SONIC_MUJOCO_zh.md)。脚本负责启动训练，不通过 API 创建 DLC 作业。
脚本读取 DLC 的节点级 `WORLD_SIZE/RANK` 和 `NPROC_PER_NODE/MASTER_ADDR/MASTER_PORT`
（[阿里云说明](https://help.aliyun.com/zh/pai/general-environment-variables)），请勿再套 torchrun。
显式的 `NNODES/NODE_RANK/NUM_GPUS` 优先于 DLC 环境变量。

| 配置 | 默认值 |
| --- | --- |
| 数据 | `datasets/scalebfm_0_1_1_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm` |
| 输出 | `outputs/wbwam_scalebfm_mode4_sonic_0_1_1` |
| 初始权重 | `models/WB-WAM/pretrain/step_037617.pt` |
| 文本缓存 | `cache/wbwam/text/scalebfm_mode4_mujoco` |
| batch / 梯度累积 | 每卡 1 / 累积 4；16 卡有效 batch=64 |
| 训练 | 15,000 optimizer steps；LR=1e-4；BF16；ZeRO-2；梯度检查点 |
| 保存 | 每 2,000 步；保留 4 个完整 checkpoint |
| 曲线 | SwanLab cloud，项目 `wbwam-g1-scalebfm-mode4-mujoco` |

video/action 两个预训练 expert 全参数训练，冻结 VAE 和 T5。严格核对预训练 backbone；仅为新的
46D state / 47D action 重置六个输入输出接口张量。原 Sonic launcher 保持原来的默认行为。
环境变量可覆盖 `DATASET_PATH`、`OUTPUT_DIR`、`BATCH_PER_GPU`、`GRAD_ACCUM` 等参数，相对路径以工作区为根目录。
有效 batch = 节点数 × 每节点 GPU 数 × 每卡 batch × 累积次数；`GRAD_ACCUM=auto` 按 `GLOBAL_BATCH_SIZE`
精确计算整数累积次数。

数据与 GR00T mode 4 launcher 相同，为 SONIC 0 + 1.1 合并集，共 14,509 episodes。
WB-WAM 的视频损失没有尾帧 padding mask，因此只使用未来视频齐全的窗口：14,507 条足够长的 episode，
7,044,022 个窗口。左目 RGB 等比例缩放并补黑边到 224×224；当前 43 个重排后的关节位置 + gravity 为 46D state；
动作 H40 / 50 Hz；视频监督为 9 帧，offset 为 0,5,…,40。

五个 body 的顺序是 pelvis、左/右 ankle roll link、左/右 wrist yaw link；每个为 xyz + 行优先 rot6d，
再接左右手 0/1 close，共 47D。数据中 body target 已是 t+1 实际到达位姿，读取时不再错移一帧。
整段 H40 共用观测时刻 pelvis XY/heading anchor，anchor z=0；anchor 只用于几何变换，不进入模型 state。
位姿按 `meta/relative_stats_heading_h40.json` 的逐时间步 q01/q99 归一化并截断，双手保留 0/1。
不改写源 parquet、视频或元数据；拒绝 H50、其他控制模式及其他视频时序。训练输出保存归一化和坐标系元数据。

新数据或新缓存首次使用时，先在一个节点生成文本缓存，再检查：

```bash
CUDA_VISIBLE_DEVICES=0 bash launcher_wbwam_scalebfm_mode4_dlc.sh --prepare-text
bash launcher_wbwam_scalebfm_mode4_dlc.sh --check-data
bash launcher_wbwam_scalebfm_mode4_dlc.sh --inspect-checkpoint
bash launcher_wbwam_scalebfm_mode4_dlc.sh --check-assets
bash launcher_wbwam_scalebfm_mode4_dlc.sh --dry-run
bash launcher_wbwam_scalebfm_mode4_dlc.sh --smoke-test
```

文本缓存使用真实 Wan T5 编码器，覆盖全部 76 条不同 prompt；设置 `TEXT_DEVICE=cpu` 可不用 GPU。
`--check-data` 不依赖权重或 GPU。`--smoke-test` 使用当前 batch 和累积配置跑两个 optimizer steps，
在 `OUTPUT_DIR_smoke` 保存完整 checkpoint，关闭 SwanLab；重复测试请换新的输出目录。
共享 GPU 测试可设置 `WBWAM_CUDA_MEMORY_LIMIT_GIB`，限制每个训练进程的 PyTorch 显存分配；正式作业默认不限制。

续训使用 `--resume OUTPUT_DIR/checkpoints/state/step_XXXXXX`，恢复保存的数据、文本缓存、batch、累积与模型配置，
要求相同总 GPU 数和原挂载路径。Sonic checkpoint 不能作为 mode 4 的续训 checkpoint。
实验输出包括 `initialization.json`、`config.yaml`、`dataset_stats.json` 和 `swanlab_run.json`。

## 2026-11-16 验证记录

31 项测试和 9 个子测试通过，覆盖原 Sonic 回归、两个 DLC launcher、真实数据行/视频边界、
与现有 pi05 实现对照的 mode 4 几何、H40 分位数、统计量保存及小型 MoT 梯度。
76 条真实 T5 embedding 及 1,645 个预训练 backbone 张量（6,020,658,368 个参数）均已校验。

使用实际 launcher，在 **4 张 A100 80GB** 上完成两个 optimizer steps：每卡 batch=1、累积=4、
BF16、ZeRO-2，使用完整合并数据集和 WB-WAM 预训练模型。
loss 分别为 **1.6232966**、**1.5018427**，视频/动作损失和梯度范数均为有限值。
已保存包含优化器和 trainer state 的完整 step-2 checkpoint，四个进程均成功退出。
启动曾遇到短暂 NAS 读取阻塞，恢复后使用相同依赖和训练配置重试成功。
已检查双节点 DLC 的两个 node rank 命令；实际 DLC 跨节点作业尚未提交。

记录位于 `outputs/wbwam_mode4_validation_20261116/verification.json`、`tests.log`、
`smoke_retry.log` 及 `full_retry_smoke/checkpoints/state/step_000002/complete.json`。
