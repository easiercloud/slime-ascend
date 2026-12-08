# FSDPTurbo pinned compatibility

Apply `0001-slime-native-fsdp2-compat.patch` to a clean checkout of
`262f5ba4ae266d62b01c7e8a2e2bc46d46d1a0c3` using `git am`.
This single patch contains the final Slime runtime compatibility changes:

| Source | Behavior |
| --- | --- |
| `fsdp_turbo/utils/device.py` | Backport upstream NPU accelerator delegation from `46dd1d1e` and `cef4e994`: use backend stream/event and allocator APIs on Torch 2.10. |
| `fsdp_turbo/training/clip_grads.py` | Recognize PyTorch 2.10 `_StridedShard` alongside `Shard` when selecting gradient-norm reduction axes for Native FSDP2 + TP. |
| `fsdp_turbo/distributed/expert_parallel/expert_fully_shard_parallel.py` | Reuse `get_mixprecision_policy(fsdp_plan)` for experts, honoring FP32/BF16, output dtype and input-cast settings. |

The combined reference commit is
`31cf3f5481f719fe8d4996a0623da8c67f21dca8`. Replayed commit IDs can differ
with committer timestamps; base, patch hash and source hashes are recorded in
`scripts/fsdp2/pinned-runtime.json`.

The source tree is identical to the previous three-patch reference
`c603902a82ca0e25db9b81befb8ce25c8908e2a0`. The single patch removes the
intermediate commit history without changing runtime behavior.

The intended core environment remains CANN 9.1.0, Python 3.12, Torch 2.10.0,
torch_npu 2.10.0.post6, Transformers 5.12.1 and Triton-Ascend 3.2.1.
No package upgrade or Docker compatibility helper is introduced.

Validation covers clean base-to-patch replay, identical final source tree,
source hashes and Python compilation. Existing CPU reference checks cover
native FSDP2 + TP/SP norms and clipped updates, configured expert precision,
and EP/CP gradient scaling. Harnesses and raw acceptance results remain in
separate experiment directories.
