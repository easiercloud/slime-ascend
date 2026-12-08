# FSDPTurbo 同步训练与续训

`--train-backend fsdp --fsdp-sync-train` 使用 Slime 原有 `train.py` 主循环。
模型由 HF 配置/权重或 provider 提供；算法支持 GRPO、GSPO、CISPO，优化器由 Turbo 工厂创建。
训练与推理设备数量分别配置，不固定为两卡加两卡。启动命令见 [训练指南](fsdp2.md)。

## 保存边界

当前 rollout 的训练完成后，保存顺序如下：

1. 所有训练 rank 同步写 DCP 模型和选定优化器的状态，各自保存 RNG 与训练进度。
2. 保存 Slime 内置数据源的游标。
3. 两者完整后写 `rollout/fsdp_committed_0000000.json`，再原子更新 `fsdp_latest.json`。

只有模型目录不构成同步续训边界。恢复校验文件哈希、训练进度、数据集及 tokenizer、
采样配置、模型/优化器配置和拓扑；不完整或不匹配时失败，不自动退回随机重训。
初始配置及 tokenizer 资产在恢复时仍须可用。

`--save CHECKPOINT_ROOT` 指定保存根目录，`--save-interval` 指定保存周期。
保存的是 FP32 主参数、优化器、各 rank 的 Python/NumPy/Torch CPU/NPU RNG、
累计 optimizer step、rollout 进度与权重版本，不经过 BF16 推理快照转换。
非默认优化器使用通用 state_dict；其分布式更新和恢复正确性仍须针对实现验证。

## 从完整边界恢复

沿用相同训练配置并添加 `--load CHECKPOINT_ROOT`。
默认读取 `fsdp_latest.json`，`--ckpt-step 0` 可显式选择已完整提交的 rollout 0。
`--num-rollout` 表示从零开始的总目标轮数；例如完成 rollout 0 后设为 2，恢复时只执行 rollout 1。
恢复较早边界时，如果保存目录中已有该轮或更晚输出，改用新的 `--save` 目录。
模型写入后、联合标记写入前失败，也应使用新目录从上一完整边界继续。

训练保存和推理发布分别使用 `--save` 与 `--update-weight-disk-dir`，目录应分开。
保存发生在当前轮的权重发布之前；冷启动恢复时，Slime 扫描已有 `weight_v*`，
从更高版本重新发布恢复后的权重，收到全部引擎确认后才开始生成。
HF 快照仅用于推理，不能替代优化器/RNG/数据游标检查点。

## 范围

- 同配置、同拓扑的冷启动续训；不提供重分片、在线扩缩容或保留推理会话的热重连。
- 恢复训练状态和数据读取位置，不保证新启动 SGLang 的生成结果与不中断运行逐 token 相同。
- 内置数据源使用单个本地数据文件，不接入 Straw、异步/partial rollout、动态过滤或定制数据源。
- 检查点根目录由单个 driver 写入；文件系统须支持同目录原子替换、硬链接及 fsync。
- 读取可信本地检查点。训练恢复能力与数值对照、生成质量和长期稳定性是独立验证项。

实现分别位于生成源码的 `fsdp_utils/checkpoint.py`、`fsdp_utils/resume.py`
及 Slime 公共保存流程。共享保存函数只在显式开启 `--fsdp-sync-train` 时增加联合提交步骤，
Megatron 保持原有行为。
