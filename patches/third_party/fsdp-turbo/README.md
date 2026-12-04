# FSDPTurbo accelerator backport

This patch retains FSDPTurbo commit
`262f5ba4ae266d62b01c7e8a2e2bc46d46d1a0c3` and backports only the
`fsdp_turbo/utils/device.py` changes from these upstream commits:

- `46dd1d1e87170a2180ceab4c3e5623f34304fe2e`: prefer backend implementations
  over native `torch.accelerator` C bindings in torch 2.9 and later.
- `cef4e9948f273a7e194ee4343511bc0a2240dbb7`: delegate NPU memory APIs to
  the NPU allocator.

The resulting local reference commit is
`20409188e34fd44a5bd1d2908d00333525f4fb54`. Its changed function has the
same AST as the upstream implementation after `cef4e994`; only the long
upstream comment is shortened. No model, configuration, dependency or Docker
code changes. This patch does not contain a Docker compatibility helper.

The intended Slime environment remains the repository's
`docker/Dockerfile.a2.ubuntu22.04.cann910.latest`: CANN 9.1.0, Python 3.12,
torch 2.10.0, torch_npu 2.10.0.post6, Transformers 5.12.1 and Triton-Ascend
3.2.1. Do not install current FSDPTurbo main over it: current main requires
newer Transformers and Triton-Ascend. This backport is a candidate for that
environment; matching metadata does not establish NPU or training correctness.

Apply the patch to a clean checkout of the base commit using `git am`.
When reproducing it, verify the base and patch hash; the new commit ID can
depend on the applying committer's timestamp.

Validation completed locally: whitespace checks, upstream function AST
equivalence, and mocked NPU/CUDA accelerator delegation. The unmodified base
fails the NPU stream/event/prebound-memory checks, so the regression check
distinguishes the fix. Actual torch 2.10 NPU operations and eight-rank FSDP training have now
completed three optimizer updates with exit code 0 in the new Docker 26
container (2026-11-21, run qwen3-fsdp8-YE0LC1Ba). Slime rollout and GRPO
integration require separate validation.

SHA-256:

- Patch: `f3be7c40b138e09ebedb09d12ee06e4a21046860da44080297bec461b50cef31`
- Patched `device.py`: `31a15a15e01a0cbbff7b18acc2a32b16f0d3ddf49195871f274d069c908b7ba3`
- Full-index Git diff of `device.py`: `c7fd908a224041f0849ce71f73684244abad54c2a62d23db846c7b07798370c5`

## Native FSDP2 parallel compatibility

Apply the numbered patches in order. In addition to the accelerator backport:

- `0002-handle-native-fsdp2-strided-shards-in-gradient-norm.patch` recognizes
  PyTorch 2.10 `_StridedShard` placements when Turbo computes the gradient norm.
  Native FSDP2 composed with TP can produce this placement; omitting its mesh
  axis undercounts the norm and can give ranks different clipping factors.
- `0003-use-configured-fsdp-mixed-precision-for-experts.patch` makes expert
  FSDP reuse Turbo's existing `get_mixprecision_policy(fsdp_plan)` helper.
  This preserves the default BF16/FP32 policy and honors an explicit FP32 plan,
  `output_dtype`, and `cast_forward_inputs` for experts as well as dense layers.

The combined reference is `c603902a82ca0e25db9b81befb8ce25c8908e2a0`.
Exact patch and source hashes are recorded in `scripts/fsdp2/pinned-runtime.json`.
The two parallel fixes change four source lines in total. CPU four-rank
reference checks cover two clipped updates with native FSDP2 + TP/SP, expert
FP32/BF16 policies, and EP/CP loss scaling. These checks and their harnesses
remain outside the production patch series.
