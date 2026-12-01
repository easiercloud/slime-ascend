# FSDPTurbo 训练后端

通过 `--train-backend fsdp --fsdp-sync-train` 运行 Slime 的单机同步策略训练。
Slime 继续负责 Ray Actor、rollout、批次排程、训练循环和 SGLang 权重发布；
FSDPTurbo 提供 FSDP2 分片、梯度范数与裁剪工具及 `OptimizerFactory`。
默认训练后端仍为 Megatron。

模型、算法和优化器接口见 [后端设计](fsdp2-integration.md)，
训练检查点与数据游标恢复见 [同步续训](fsdp2-sync-resume.md)。
当前交付只保留训练适配，验收 fixture、独立 oracle、验收报告入口及本次新增的 FSDP 测试不随正式补丁交付。

## 构建与环境

外层仓维护环境和补丁，`slime/` 是固定上游应用补丁后的运行源码。
以 `patches/MANIFEST.toml` 的文件、顺序和 SHA256 为准；不要仅提交修改后的子模块指针。
在独立、干净的检出中执行：

```bash
python scripts/check_patch_manifest.py
bash build.sh
```

`build.sh` 会清理子模块，不应在含未保存修改的开发目录执行。
最终生成源码应包含训练、checkpoint 和推理发布代码，不包含已删除的验收模块和专用测试入口。

A2 核心运行版本是 CANN 9.1.0、Python 3.12、torch 2.10.0、
torch_npu 2.10.0.post6、Transformers 5.12.1。
FSDPTurbo 使用基线 `262f5ba4ae266d62b01c7e8a2e2bc46d46d1a0c3`
及 [NPU accelerator 回移补丁](../../patches/third_party/fsdp-turbo/README.md)。
完整检查项见 `scripts/fsdp2/pinned-runtime.json`；版本匹配只说明环境元数据满足约束，不能证明数值精度。

需要隔离训练解释器时，在镜像原 Python 下执行：

```bash
bash scripts/install-fsdp-environment.sh /absolute/FSDPTurbo /absolute/new-fsdp-venv
```

该脚本检查 provider 与固定版本，创建独立 venv 并安装 `requirements/fsdp2.txt`。
仅训练 Actor 使用 `--fsdp-python-executable`；driver 和 SGLang 保留原解释器。
脚本不会拉取镜像、修改宿主驱动或安装共享 Torch。源码、模型、数据和输出目录须对相关进程可见。

## 模型来源与资源

- 读取已有权重：`--hf-checkpoint MODEL_DIR` 加载本地 HF 配置及权重。
- 按配置随机初始化：`--fsdp-random-init --fsdp-model-config MODEL_DIR/config.json`。
  该目录还需有匹配的 tokenizer；如提供 `--hf-checkpoint`，应指向同一目录。
  SGLang 以 dummy 权重启动，Slime 发布实际初始训练权重后才开始生成。
- 通过 HF Auto 类或自定义 provider 选择模型，不在适配层固定 Qwen 配置。
  具体架构仍须同时受所安装的 Transformers 和 SGLang 支持。
- 训练卡数由 `--actor-num-gpus-per-node` 决定；推理卡数由 `--rollout-num-gpus`
  和 `--rollout-num-gpus-per-engine` 决定。按已分配设备选择数量，并配置相容的 batch 排程。

## 同步训练示例

从外层仓根目录运行。先设置已有模型、math 奖励所需 `prompt`/`label` 数据、
已分配卡数、可写输出目录以及训练/推理解释器。训练与推理使用分开的设备。

```bash
PYTHONPATH="$PWD/slime${PYTHONPATH:+:$PYTHONPATH}" "$BASE_PYTHON" slime/train.py \
  --train-backend fsdp --fsdp-provider fsdpturbo --fsdp-sync-train \
  --fsdp-python-executable "$FSDP_PYTHON" \
  --hf-checkpoint "$HF_MODEL_DIR" \
  --actor-num-nodes 1 --actor-num-gpus-per-node "$TRAIN_DEVICES" \
  --num-gpus-per-node "$DEVICES_PER_NODE" \
  --rollout-num-gpus "$ROLLOUT_DEVICES" \
  --rollout-num-gpus-per-engine "$SERVING_TP" \
  --prompt-data "$PROMPT_DATA" --input-key prompt --label-key label \
  --rm-type math --advantage-estimator grpo \
  --rollout-batch-size "$ROLLOUT_BATCH_SIZE" \
  --n-samples-per-prompt "$SAMPLES_PER_PROMPT" \
  --global-batch-size "$GLOBAL_BATCH_SIZE" \
  --micro-batch-size "$MICRO_BATCH_SIZE" \
  --rollout-max-response-len "$MAX_RESPONSE_LEN" \
  --rollout-top-p 1 --rollout-top-k -1 \
  --num-rollout "$NUM_ROLLOUTS" \
  --save "$CHECKPOINT_DIR" --save-interval "$SAVE_INTERVAL" \
  --update-weight-transport disk --update-weight-disk-dir "$WEIGHT_DIR" \
  --update-weight-disk-keep-files --flush-cache-interval 1 \
  --distributed-backend hccl
```

按模型补充 tokenizer、chat-template 及 SGLang 配置。
随机初始化时，用前述配置来源参数替换已有权重参数。独立实验使用新的 checkpoint 和发布目录。
正常训练使用 Slime 日志，不生成被移除的验收专用 `result.json`。

也可使用 `examples/fsdp2/run-sync-train.sh` 作为参数模板：必须设置真实本地数据集
`FSDP_PROMPT_DATA`、模型来源、`FSDP_SAVE_DIR` 和 `FSDP_WEIGHT_DIR`。
该脚本默认使用 `prompt`/`label` 和 F1 奖励，可按任务调整；训练/推理卡数由
`FSDP_TRAIN_DEVICES`、`FSDP_ROLLOUT_DEVICES`、`FSDP_DEVICES_PER_ENGINE` 配置。
脚本直接调用 `train.py`，沿用现有 Ray 配置或原生启动，不再创建固定四卡验收集群，也不执行全局 `ray stop`。

## 支持边界

支持 GRPO、GSPO、CISPO，通过 Slime 公共优势与策略公式计算更新；
FP32 主权重、BF16 计算、FP32 梯度规约，使用选定优化器更新分片参数。
HF BF16 快照用于推理；训练续训另用含优化器、RNG 和数据游标的检查点。

当前要求单节点、object-store、内置同步 rollout/data source、完整磁盘权重更新和 TP-only SGLang。
不接入多节点、offload、同卡训推、critic/reference/KL/OPD、容错、routing replay、
异步/partial rollout、动态 batching/sampling、量化推理或自定义策略/rollout hooks。
参数校验以生成源码中的 `slime/backends/fsdp_utils/arguments.py` 为准。
功能接口的存在不代表所有模型、优化器、训推精度和长期收敛已经验证。
