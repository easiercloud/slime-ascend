# FSDPTurbo 后端适配

FSDP2 作为 Slime 的另一训练后端接入，保留原有 Actor、模型提供、训练编排与推理发布的职责边界。外层构建遵循 [开发指南](../development.md) 和 [补丁维护规则](../../patches/README.md)，从 `18868a79` 应用 MANIFEST 中的 Slime 补丁。

## 代码职责

```mermaid
flowchart TD
    Loop["train.py · Slime 同步主循环"] --> Group["RayTrainGroup · 启动 worker 与调度"]
    Group --> MG["MegatronTrainRayActor"]
    Group --> FS["FSDPTrainRayActor"]
    FS --> Provider["model.py · HF 模型 provider 与分片"]
    FS --> Trainer["FSDPTrainer · 优化步和分片梯度"]
    Batch["BatchBuilder · 组内 reward 与微批排程"] --> MG
    Batch --> Trainer
    MG --> Policy["ppo_utils · 优势与策略数学"]
    Trainer --> Adapter["fsdp_utils/loss.py · HF 回答 logprob 与 mask"]
    Adapter --> Policy
    FS --> DCP["checkpoint.py · 模型 / 优化器 / RNG"]
    FS --> Export["weight_sync.py · HF 推理快照"]
    Export --> Receiver["publication.py · 受管 SGLang 重载和版本回执"]
```

Ray actor 注册、可选训练 Python、同步训练和 DCP/数据游标沿用 Slime 的编排接口。FSDP 随实际 world size 分片，基类负责 NPU、WORLD 和 Gloo，训练器在已有 WORLD 上安装 Turbo 的 NPU 委托。训练器通过 Turbo OptimizerFactory 创建选中的优化器，在 FP32 DTensor 主分片上更新。Torch 原生 FSDP2 负责参数与梯度并行。

梯度范数与裁剪使用 FSDPTurbo 的 `compute_grad_norm()` 和 `clip_grad_by_norm()`。Slime 在计算范数前检查是否存在有效梯度，允许 MoE 未参与专家的梯度为 None，在裁剪前检查范数是否有限。Turbo 根据 DTensor 的分片维度选择归约组。

## 模型和拓扑

- **加载已有权重。** `--hf-checkpoint /path/to/model` 读取该目录的 HF 配置和权重。
- **按配置随机初始化。** `--fsdp-random-init --fsdp-model-config /path/to/model.json --seed 1234` 用 HF Auto 类构造模型。在线时将配置命名为 `config.json`，与相同架构和词表的 tokenizer 资产放在一起。SGLang 以 dummy 权重启动，Slime 在 `training_ready()` 前发布并确认实际的 actor 初始权重。该目录可以没有任何预训练权重。
- **模型扩展。** `--fsdp-model-provider package.module.provider` 或原仓的 `--custom-model-provider-path` 选择 FSDP provider。回调签名为 `provider(config, *, checkpoint, dtype, seed)`，返回使用 HF 权重命名与配置的未包裹 decoder-only causal LM，`checkpoint=None` 代表随机初始化。模型若需自定义 HF 配置类，可以在 provider 模块注册该配置。
- **分片扩展。** 默认从模型声明的 `_no_split_modules` 选分片模块。也可通过 `--fsdp-wrap-modules 'model.layers.{*}'` 提供 FSDPTurbo 路径。共享参数保持同一归属。
- **卡数。** 通过 `--actor-num-nodes`、`--actor-num-gpus-per-node` 设置训练节点和每节点卡数，`--rollout-num-gpus`、`--rollout-num-gpus-per-engine` 独立设置推理资源。`--fsdp-config` 选择 Turbo 并行计划，按独立数据分区数配置 batch 排程；推理保持 TP-only SGLang。多节点训练沿用原 Ray rendezvous，训练保存和磁盘发布要求相关节点共同可访问的目录。

`config.json` 描述模型结构。HF 目录负责初始权重读取，推理快照写模型配置及 BF16 权重。续训使用 `--save` / `--load` 的 DCP 与数据游标，恢复训练参数、选中优化器的状态、RNG 和进度后，再发布新的 HF 版本。

## 优化器扩展

`fsdp_utils/optimizer.py` 将 Slime 配置与参数组适配到 FSDPTurbo 的 `OptimizerFactory.create()`。工厂可使用 `torch.optim` 中的类型、Turbo 已注册的名称，或自定义构造回调。

| 选项 | 契约 |
| --- | --- |
| `--fsdp-optimizer-type` | 工厂 source 名称，默认 `AdamW`，也可选择 `Adam`、`SGD` 或已注册类型 |
| `--fsdp-optimizer-kwargs` | JSON 对象，传递优化器专用构造参数，例如 SGD 的 momentum。lr、weight decay 与 params 由 Slime 选项和参数组管理 |
| `--fsdp-optimizer-provider` | `constructor(param_groups, **kwargs)`，作为 Turbo 的 `custom_fn`，返回 Torch-compatible Optimizer |
| `--fsdp-optimizer-param-groups` | `function(model, args)`，接收 FSDP2 wrap 后的 HF 根模型，返回参数组及各组的 lr、weight_decay 或优化器专用设置 |

默认参数组包含全部可训练参数，每个参数出现一次。回调可以按模型名称和参数维度组织分组，排除 frozen 参数，并设置不同学习率或 decay。Adam/AdamW 的现有 beta、eps 参数继续映射到构造器，其他类型与自定义 provider 使用自己的 kwargs。当前学习率调度采用 constant。

```bash
--fsdp-optimizer-type Adam --fsdp-adam-beta1 0.9
--fsdp-optimizer-type SGD --fsdp-optimizer-kwargs '{"momentum":0.9}'
--fsdp-optimizer-type MyMuon --fsdp-optimizer-provider my_package.build_muon \
  --fsdp-optimizer-param-groups my_package.muon_parameter_groups
```

Muon 等实现可通过上述回调和工厂注册入口扩展。算法的参数形状和分布式布局要求由对应实现满足。Torch 原生 Muon 只接受二维参数，完整语言模型的 Muon/辅助 optimizer 分组与 DTensor 实跑需要专项适配和验收。

DCP 沿用选中优化器的通用 state_dict，不约束其状态必须包含 Adam moments。checkpoint 记录实际 optimizer class、参数组成员与设置，恢复前核对配置，恢复后核对参数组。保留旧默认 AdamW checkpoint 的读取路径。工厂可构造某种优化器，不代表其 DTensor 更新与冷启动恢复已经通过验证。

## 更新与发布

策略用公共 `--advantage-estimator` 选择 `grpo`、`gspo` 或 `cispo`。CISPO 可设 `--eps-clip 1 --eps-clip-high 0.2` 来关闭下界并设置上界。GSPO 的概率比需要一条完整 rollout 的有效 token，分段样本会在 FSDP 更新前报错。默认 old policy 在 `eval()` 和 `no_grad()` 下整轮冻结，随后回到 `train()`，显式恢复并检查 FP32 DTensor 主分片。FSDP loss adapter 复用 Slime 的 advantage 计算及原有 `torch.compile` 策略函数，负责 padded 输入的 logprob、掩码归约与分片梯度累积。

受管权重发布使用 Slime 原生 Ray/SGLang 流程。每个 rank 参与 DTensor 聚合，rank 0 原子发布 BF16 HF 快照，保留整数等非浮点 buffer 的 dtype。tied 权重按模型的 embedding/head 接口验证。Ray 对所有 engines 暂停、清缓存、重载并确认版本。DCP 续训文件与这些快照各有自己的目录和版本边界。

## 环境和交付范围

A2 环境使用原仓核心版本 CANN 9.1、Python 3.12、torch 2.10、torch-npu post6、Transformers 5.12.1。按 [FSDPTurbo 回移说明](../../patches/third_party/fsdp-turbo/README.md) 准备 provider。需要隔离训练解释器时，可走 `scripts/install-fsdp-environment.sh`，再传 `--fsdp-python-executable`。

正式补丁仅交付训练适配，移除固定 fixture、独立 oracle、验收 RPC、observer 钩子和本次新增的 FSDP 测试。生产 Actor 只负责训练、保存与发布，正常主循环使用 Slime 日志。模型、算法、优化器、数值精度和训推一致性需要分别验证；接口可配置不等于所有组合均已验收。启动和恢复配置见 [训练指南](fsdp2.md) 与 [续训说明](fsdp2-sync-resume.md)。
