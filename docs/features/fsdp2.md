# FSDPTurbo 训练后端

通过 `--train-backend fsdp --fsdp-sync-train` 运行 Slime 的同步策略训练。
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
及 [NPU accelerator 和并行兼容补丁](../../patches/third_party/fsdp-turbo/README.md)。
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
- 训练节点数和每节点卡数由 `--actor-num-nodes`、`--actor-num-gpus-per-node` 决定；推理卡数由 `--rollout-num-gpus`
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

## Turbo 并行计划与多机

不指定 `--fsdp-config` 时保留原纯 FSDP 默认。指定本地 YAML 时，使用 Turbo 原生
`load_config_from_yaml` 和并行计划；Slime 只适配样本分区、策略 logprob、梯度和恢复边界。
模型来源、优化器和训练排程仍由 Slime 参数负责。

| 并行方式 | Turbo 配置字段 |
| --- | --- |
| FSDP / HSDP / 数据复制 | `fully_shard_parallel_size`；复制维由实际 world size、FSDP 与 TP 大小推导 |
| TP / SP | `tensor_parallel_size`、`tp_plan.colwise_parallel/rowwise_parallel/sequence_parallel` |
| EP / 专家 FSDP / 专家数据复制 | `expert_parallel_size`、`expert_fully_shard_parallel_size`、`ep_plan`；专家复制维由 world size 推导 |
| Ulysses CP | `ulysses_parallel_size`、`cp_plan.ulysses_function_patches` |
| KV-AllGather CP | `kv_allgather_parallel_size`、`cp_plan.kv_allgather_function_patches` |

字段均位于 `distributed` 下。完整计划的模块路径、attention patch 和 dispatcher 必须匹配
所选模型与硬件；SP 范数层的输入/输出边界使用 Torch 布局适配，范数计算后恢复完整序列，
不宣称整个 Transformer 的激活均按序列分片。CP 当前适配 full-causal 文本 attention，
滑窗和线性混合 attention 需要模型专用适配。PP、VP 不在本仓固定 Turbo
版本的配置中。未识别的 distributed 字段会报错，不会静默当作已经启用。

例如以下 Qwen3 文本模型计划使用 TP=2；四个训练 rank 下，FSDP=2。
同一配置既可运行在单机四卡，也可运行在两机各两卡：

```yaml
distributed:
  fully_shard_parallel_size: 2
  tensor_parallel_size: 2
  tp_plan:
    colwise_parallel: ['*.self_attn.q_proj', '*.self_attn.k_proj', '*.self_attn.v_proj', '*.mlp.gate_proj', '*.mlp.up_proj']
    rowwise_parallel: ['*.self_attn.o_proj', '*.mlp.down_proj']
  fsdp_plan:
    param_dtype: bf16
    reduce_dtype: fp32
    fsdp_implementation: native
```

```bash
export RAY_ADDRESS=auto
export FSDP_TRAIN_NODES=2 FSDP_TRAIN_DEVICES=2 FSDP_DEVICES_PER_NODE=8
export FSDP_CONFIG=/absolute/shared/tp2.yaml
bash examples/fsdp2/run-sync-train.sh
```

Ray 集群应预先连接好各节点；训练解释器、源码和模型资产需要在各节点同路径可访问。
checkpoint 根目录必须是训练节点共同可读写的共享目录，推理快照目录还需对全部
SGLang engines 可读。同名的两块本地盘不是共享目录。Slime 沿用现有 Ray placement 和
Actor rendezvous，不增加第二套多机启动引擎。

TP 与 CP ranks 共享同一份 rollout 数据，独立样本分区数为
`world_size / (TP * KV-AllGather * Ulysses)`；EP 不扣减这个分区数。
CP 按全局位置对齐回答 token，归并完整 response logprob 后计算原有策略公式。
训练恢复记录实际 mesh 和计划，继续要求相同配置与拓扑。
`fsdp_plan.param_dtype: fp32` 可选择 FP32 前后向；未指定时沿用 BF16 计算、
FP32 主权重与规约。专家 FSDP 使用同一精度计划。当前接入使用 Native FSDP2，
不开放 Turbo custom FSDP、CPU offload 或量化训练。

## 支持边界

支持 GRPO、GSPO、CISPO，通过 Slime 公共优势与策略公式计算更新；
FP32 主权重、BF16 计算、FP32 梯度规约，使用选定优化器更新分片参数。
HF BF16 快照用于推理；训练续训另用含优化器、RNG 和数据游标的检查点。

当前要求 object-store、内置同步 rollout/data source、完整磁盘权重更新和 TP-only SGLang。
不接入同卡训推、训练 offload、critic/reference/KL/OPD、容错、routing replay、
异步/partial rollout、动态 batching/sampling、量化推理或自定义策略/rollout hooks。
参数校验以生成源码中的 `slime/backends/fsdp_utils/arguments.py` 为准。
功能接口的存在不代表所有模型、优化器、训推精度和长期收敛已经验证。
