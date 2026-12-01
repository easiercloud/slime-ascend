# FSDPTurbo training backend

The FSDP backend adds single-node synchronous policy training to Slime through
`--train-backend fsdp --fsdp-sync-train`. Slime owns Ray actor placement, rollout
collection, batch scheduling, training orchestration and SGLang weight reloads.
FSDPTurbo provides native FSDP2 sharding, gradient norm/clipping utilities and its
`OptimizerFactory`. The existing Megatron backend remains the default.

## Models, policy losses and optimizers

The model adapter accepts local Hugging Face decoder-only causal language models
through `AutoConfig` and `AutoModelForCausalLM`; it is not tied to Qwen3. Two
initialization sources are available:

- Pretrained: `--hf-checkpoint MODEL_DIR` loads local configuration and weights.
- Random initialization: `--fsdp-random-init --fsdp-model-config CONFIG` constructs
  parameters from a local HF configuration. For synchronous SGLang training,
  `CONFIG` must be `config.json` (or its directory) alongside compatible tokenizer
  assets. `--hf-checkpoint`, if provided, must name that same directory. Slime
  starts SGLang with dummy weights and publishes the initial training weights
  before the first rollout.

`--fsdp-model-provider package.function` can supply an unwrapped HF-compatible
model. Its interface is `provider(config, *, checkpoint, dtype, seed)`, where
`checkpoint` is a local directory for pretrained initialization and `None` for
random initialization. The adapter preserves tied embeddings and requires
materialized parameters. FSDP wrap units come from the model's `_no_split_modules`
metadata, or from decoder module paths selected by `--fsdp-wrap-modules`.
The configuration/provider interface does not imply that every architecture is
supported by both the installed Transformers and SGLang versions.

Policy training supports GRPO, GSPO and CISPO through Slime's shared policy
formulas. Slime's BatchBuilder supplies normalized rewards and the optimizer-step
schedule. The trainer freezes old-policy log probabilities for the entire rollout
in evaluation mode, returns to training mode, and accumulates the scheduled
microbatches before each optimizer step.

`--fsdp-optimizer-type` selects a Turbo `OptimizerFactory` optimizer (default
`AdamW`). `--fsdp-optimizer-kwargs` passes optimizer-specific JSON options;
`--fsdp-optimizer-param-groups` supplies a `(model, args)` callback for parameter
groups, and `--fsdp-optimizer-provider` supplies a custom constructor. Slime adapts
the common learning rate and parameter groups. An available optimizer name is
not a claim that its distributed update and checkpoint behavior have been
validated for every model.

The current sharding policy uses FP32 master parameters, BF16 compute parameters
and FP32 gradient reduction. This configuration describes the implementation;
numerical agreement with another backend or serving runtime requires a separate
comparison on the chosen model and inputs.

## Environment and synchronous training

Run the driver with the serving Python and pass an absolute training interpreter
path with `--fsdp-python-executable`. Only training Ray actors use that
interpreter. The checkout, model/tokenizer assets, prompt data, checkpoint root
and disk publication directory must be accessible to the relevant processes.
Use the runtime versions and accelerator setup required by the Slime-Ascend
delivery and the selected Turbo revision.

The example below uses an existing local math dataset with `prompt` and `label`
fields. Set the shell variables to your model, data, writable directories and
allocated resources before running it. Choose batch sizes compatible with the
training world size and Slime's batch schedule. Training and serving use separate
devices; their counts are configured independently rather than pinned to an
acceptance fixture.

```bash
python train.py \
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

Add the model's normal tokenizer/chat-template and serving options as needed.
For config-based initialization, replace the pretrained source option with
`--fsdp-random-init --fsdp-model-config "$HF_MODEL_DIR/config.json"`; keep the
tokenizer assets in that directory. Use a new checkpoint/publication destination
for an independent run.

Each weight publication gathers DTensors, writes a complete BF16 HF snapshot to
a versioned directory, and uses Slime's SGLang disk-reload interface. Serving is
paused, its cache is flushed, and the driver checks reload acknowledgements and
the reported version before generation resumes. A BF16 inference snapshot is
separate from a resumable training checkpoint.

## Saving and resuming training

Use the shared `--save` and `--load` checkpoint-root options. Synchronous saves
bind the trainer state (model, optimizer, per-rank RNG and training progress) to
Slime's serialized dataset cursor at a committed rollout boundary. A resume
checks the boundary and the dataset/tokenizer configuration before continuing.
The initial model configuration and assets must remain available.

To resume, repeat the training configuration with `--load "$CHECKPOINT_DIR"`.
`--ckpt-step` optionally selects a saved rollout ID; otherwise the latest
committed boundary is used. `--num-rollout` is the total target rollout count,
not the number of additional rollouts. Rewinding into a checkpoint root that
already contains that or later output requires a new `--save` destination.
The former low-level `--fsdp-checkpoint-save` and `--fsdp-checkpoint-load` options
are not production CLI entry points.

## Acceptance tools

Fixed fixtures, independent numerical oracles, state probes, runtime checks and
acceptance audit reports live in [`tests/fsdp_acceptance`](../../tests/fsdp_acceptance/README.md).
The production `train.py` path does not import that package. Normal training
continues to use Slime's logging; acceptance-only JSON reports are generated by
the standalone test runner.

For example, from the repository root in an already configured Ray/NPU
environment:

```bash
PYTHONPATH="tests:${PYTHONPATH:-}" python -m fsdp_acceptance.run \
  --check init --report /tmp/fsdp-init.json \
  --fsdp-python-executable "$FSDP_PYTHON" \
  --actor-num-nodes 1 --actor-num-gpus-per-node "$TRAIN_DEVICES" \
  --num-gpus-per-node "$DEVICES_PER_NODE" --distributed-backend hccl
```

Select `--check model`, `grpo`, `checkpoint` or `online` for the other checks.
Their fixtures have their own model, batch and resource requirements; see the
test package README rather than copying those constraints into a production
recipe. The former `train.py --fsdp-init-only`, `--fsdp-model-check`,
`--fsdp-grpo-check`, `--fsdp-checkpoint-check`, `--fsdp-online-check` and
`--fsdp-init-report` arguments have been removed. Use the standalone runner's
`--check` selection and `--report` output instead.

## Current scope

The production path requires one node, object-store rollout transport, the
built-in synchronous SGLang rollout/data source, full disk weight updates and
TP-only serving. The number of training devices follows the runtime world size;
the serving device count must be divisible by `--rollout-num-gpus-per-engine`.

It rejects unsupported features rather than silently ignoring them: colocation
and offload, critic/reference/teacher models and KL/OPD, fault tolerance, routing
replay, multimodal or partial rollouts, dynamic batching/sampling, custom policy
or rollout hooks, quantized serving and asynchronous checkpoint state. Check
`slime/backends/fsdp_utils/arguments.py` for the precise validation rules.

The FSDP adapter does not import the Megatron training stack. Turbo's optional
CUDA op registration can still import TransformerEngine on NPU; interpreter
isolation does not imply that every transitive Turbo dependency is absent.
The acceptance runtime check records that distinction explicitly.
