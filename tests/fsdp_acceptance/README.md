# FSDP acceptance tools

These opt-in tools exercise the real Slime actor, BatchBuilder, FSDPTurbo
trainer, checkpoint and Ray/SGLang publication interfaces. They are not part
of the production backend and are not imported by `train.py`.

Run from the repository root. Both the driver and training interpreter must
have access to the repository and this **absolute** test package path:

```bash
export PYTHONPATH="$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
export FSDP_PYTHON=/absolute/path/to/training/python
python -m fsdp_acceptance.run --help
```

The Ray workers must use the intended accelerator runtime. The initialization
check also starts one CPU-only serving-environment probe, whose interpreter
must provide SGLang. No tool searches for free devices or stops other users'
processes. Choose a machine and device allocation before running.

## Commands

The common options below use one node. `init` accepts any positive training
world size; the existing numerical fixtures deliberately use two ranks.

```bash
COMMON=(
  --fsdp-python-executable "$FSDP_PYTHON"
  --actor-num-nodes 1 --actor-num-gpus-per-node 2
  --num-gpus-per-node 2 --distributed-backend hccl
)
MODEL=(--hf-checkpoint /absolute/path/to/local/hf-model)

python -m fsdp_acceptance.run "${COMMON[@]}" \
  --check init --report /absolute/path/to/reports/init.json

python -m fsdp_acceptance.run "${COMMON[@]}" "${MODEL[@]}" \
  --check model --report /absolute/path/to/reports/model.json

python -m fsdp_acceptance.run "${COMMON[@]}" "${MODEL[@]}" \
  --check grpo --report /absolute/path/to/reports/grpo.json \
  --rollout-batch-size 2 --n-samples-per-prompt 4 \
  --global-batch-size 4 --micro-batch-size 2

python -m fsdp_acceptance.run "${COMMON[@]}" "${MODEL[@]}" \
  --check checkpoint --report /absolute/path/to/reports/checkpoint.json \
  --checkpoint-save /absolute/path/to/test-checkpoints \
  --rollout-batch-size 2 --n-samples-per-prompt 4 \
  --global-batch-size 4 --micro-batch-size 2
```

`--checkpoint-load /absolute/path/to/iter_0000000` optionally starts the
checkpoint fixture from a committed same-topology trainer checkpoint. These
low-level options belong only to this tool; production training uses the
normal `--save`/`--load` checkpoint roots.

For a configuration-created model, replace `MODEL` with
`--fsdp-random-init --fsdp-model-config /absolute/path/to/config.json`, and
supply matching tokenizer assets where the common Slime data pipeline needs
them. The fixed synthetic GRPO tokens use Qwen3's token range and EOS ID; this
fixture is not a general model-compatibility test. The model and GRPO numerical
oracles use their independent default AdamW reference and reject custom
optimizer selections. This restriction does not limit the production backend's
OptimizerFactory interface.

The online check uses exactly two training and two serving devices, one TP2
engine, two live rollouts, local model/tokenizer assets, a real reward setup and
a local prompt file. Add the existing Slime/SGLang rollout and reward options
for that dataset to the following skeleton:

```bash
python -m fsdp_acceptance.run \
  --check online --report /absolute/path/to/reports/online.json \
  --fsdp-python-executable "$FSDP_PYTHON" --distributed-backend hccl \
  --actor-num-nodes 1 --actor-num-gpus-per-node 2 --num-gpus-per-node 4 \
  --rollout-num-gpus 2 --rollout-num-gpus-per-engine 2 \
  --hf-checkpoint /absolute/path/to/local/hf-model \
  --num-rollout 2 --prompt-data /absolute/path/to/prompts.jsonl \
  --update-weight-transport disk --update-weight-mode full \
  --update-weight-disk-dir /absolute/path/to/test-publications \
  --update-weight-disk-keep-files --flush-cache-interval 1
```

The online check requires nonzero policy advantages and a nonzero gradient.
Its fixed-input serving logprob probe checks that publication changes the
policy; it is not a calibrated, full-vocabulary training/inference precision
acceptance test. It disposes only its own rollout engines when finished.

## Entry points and boundaries

| File | Responsibility |
| --- | --- |
| `run.py` | Test-only CLI, fixed-fixture validation and dispatch |
| `test_actor.py` | `AcceptanceFSDPActor` extends the normal actor with probes |
| `preflight.py` | Real actor initialization, collective and environment checks |
| `model_check.py` | Independent causal-LM forward/gradient/AdamW comparison |
| `grpo_fixture.py` | Fixed segmented samples through the normal BatchBuilder |
| `grpo_check.py` | Stepwise independent GRPO oracle and unchanged tolerances |
| `checkpoint_check.py` | Trainer/RNG/state digests and exact fresh-actor continuation |
| `online_check.py` | Live rollout, training and native Ray/SGLang disk publication |
| `audit.py` | Optional standalone `SyncReport`; does not participate in training decisions |

All three actor-based drivers inject `AcceptanceFSDPActor` through the existing
`actor_cls` argument. The production actor exposes only its normal lifecycle,
training, save and publication methods. `observe_training` temporarily wraps
an actor's actual trainer forward, gradient-clipping and optimizer-step
methods, preserving their return values. It captures frozen old logprobs,
pre-clip gradients and post-step weights for the independent oracle and restores
the original methods even on failure. It does not contain a second copy of the
production training loop or policy formulas.

The GRPO oracle remains a **stepwise same-input-weights** comparison: it copies
the actor's current FP32 weights before each reference step while keeping its
own AdamW moments and initial old-policy logprobs. Its report explicitly does
not claim independent multistep trajectory equivalence. Checkpoint acceptance
covers trainer state and exact continuation with fixed input, not the online
rollout data cursor. An exit failure or report with `passed: false` must not be
reported as numerical acceptance.

## Migrating old commands

| Removed production option | Independent tool option |
| --- | --- |
| `--fsdp-init-only` | `--check init` |
| `--fsdp-model-check` | `--check model` |
| `--fsdp-grpo-check` | `--check grpo` |
| `--fsdp-checkpoint-check` | `--check checkpoint` |
| `--fsdp-online-check` | `--check online` |
| `--fsdp-init-report PATH` | `--report PATH` |
| `--fsdp-checkpoint-save PATH` | `--checkpoint-save PATH` |
| `--fsdp-checkpoint-load PATH` | `--checkpoint-load PATH` |

Replace `python train.py` with `python -m fsdp_acceptance.run` for these checks.
Normal synchronous training remains `python train.py --train-backend fsdp
--fsdp-sync-train ...` and does not recognize acceptance options. Test code can
import `parse_acceptance_args(argv=None)` to validate tool configuration without
launching actors. CPU unit tests run with `PYTHONPATH="$PWD/tests:$PYTHONPATH"
python -m pytest tests/test_fsdp_*.py tests/fsdp_acceptance/test_observation.py`.
