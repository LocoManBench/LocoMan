# WB-WAM 在 LocoMan 数据上的后训练

对应 LocoMan 项目的 `train/launcher_wbwam_mujoco.sh`。这是基于官方 WB-WAM 模型和损失的
新动作空间适配，不等同于官方 HumanoidArena 的 40 维 reference-action 配置。

## 数据与初始化

- 默认直接读取 `data/sonic_six_isaacsim_left` 中的 LeRobot v2.1 视频。设置 `DATASET_PATH=data/sonic_six_mujoco_left` 可使用 MuJoCo 图像训练。
- 图像：当前 `observation.images.head_camera_left`，保持比例缩放并补黑边至 224×224。
- 状态：46 维，依次为左腿 6、右腿 6、腰 3、左臂 7、右臂 7、左手 7、右手 7、projected gravity 3。
  关节来自 `observation.state`，重力来自 `observation.projected_gravity`。只使用当前时刻的状态。
- 动作：`[action.motion_token(64), action.left_hand_close(1), action.right_hand_close(1)]`。
  不进行动作时间偏移，不改成关节增量。双手 `0=张开，1=闭合`。
- 归一化：复用当前数据 `meta/stats.json`，state 和 motion token 采用 q01/q99 映射到 `[-1,1]`
  并截断，常量维置零；手部标签保持 0/1。每次训练保存所使用统计的副本。
- 默认每个样本预测 40 步、50 Hz 动作；视频监督取偏移 `0,5,10,...,40` 共 9 帧。
  未来图像用于官方视频/IDM 训练目标。推理仅要求当前图像、当前状态和任务文字。
  Wan VAE 要求帧数为 `4k+1`；动作 horizon 为 `(帧数-1)×视频步长`。
  设置 `NUM_VIDEO_FRAMES=33 VIDEO_STRIDE=4` 可使用官方配置的 128 步时域。
  全部可用 episode 参与训练；未设置独立验证集，也未以训练集上的 loss 作为任务成功率。

默认初始化为作者的 **pretrain `step_037617.pt`**。保留全部视频和动作 Transformer 主干；
重建 `action_encoder`、动作 `head`、`proprio_encoder` 的 weight/bias，共 6 个参数张量。
原因是官方 96 维接口的关节/根/手语义与这里的 SONIC token 接口不同，不能只按形状截断复制。
其它参数缺失、额外键或维度不符都会报错；结果写入训练目录的 `initialization.json`。

代码固定起点：`WB-WaM/WB-WAM-Official@6a9bf12d6c36d42ec66ee2aa7235ea2058175c40`。
模型固定 revision 与 SHA256 见 `scripts/download_sonic_assets.py`。
完整 WB-WAM checkpoint 已含两个主干，因此跳过原始 Wan video DiT 和额外 ActionDiT 初始化文件。
VAE/T5 使用官方 Wan `.pth` 文件，设置 `redirect_common_files=false`；不依赖返回 404 的 converted 仓库。

## 环境与训练

从 LocoMan 项目根目录运行。环境安装和基础权重下载可以分别执行。

```bash
bash train/setup_env.sh
train/.venv-wbwam/bin/python train/repo/WB-WAM-Official/training/scripts/download_sonic_assets.py --output models/wbwam
bash train/launcher_wbwam_mujoco.sh --check-data
bash train/launcher_wbwam_mujoco.sh --check-assets
bash train/launcher_wbwam_mujoco.sh
```

默认使用各节点全部可见 GPU，每卡 batch 为 1，梯度累积为 64。Isaac Sim 训练集包含 18,000 条轨迹和 10,140,688 个可用训练窗口。MuJoCo 训练集包含 4,549 条轨迹和 2,392,151 个可用训练窗口。文本缓存与评测共用 `eval/sync_eval_mujoco_wbwam/text_embeddings/`，增加新指令时可以用 `--prepare-text` 生成嵌入。

首次训练由主节点提示登录个人 SwanLab 账号。断点恢复使用 `--resume /path/to/checkpoints/state/step_XXXXXX`，保持原 GPU 总数和共享目录。[多机启动与日志](../../../../README.md#训练)
