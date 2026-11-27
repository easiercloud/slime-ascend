"""Conservative Qwen3 model loading and native FSDP2 through FSDPTurbo.

Provider and Transformers imports stay lazy to preserve the serving interpreter.
This module owns no rollout, checkpoint export or GRPO policy.
"""

from pathlib import Path

import torch
import torch.nn.functional as F


def load_qwen3(checkpoint, dtype):
    from transformers import AutoConfig, AutoModelForCausalLM

    checkpoint = Path(checkpoint)
    if not (checkpoint / "config.json").is_file():
        raise ValueError("Expected a local Hugging Face checkpoint with config.json")
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if config.model_type != "qwen3":
        raise ValueError(f"This model milestone supports dense qwen3 only, got {config.model_type}")
    if config.attention_dropout != 0:
        raise ValueError("Deterministic model validation requires attention_dropout=0")
    config.use_cache = False
    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint, config=config, dtype=dtype, attn_implementation="eager",
        local_files_only=True, trust_remote_code=False, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Incomplete checkpoint loading: {key}={info[key]}")
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Checkpoint loading left meta tensors")
    if config.tie_word_embeddings and model.model.embed_tokens.weight is not model.lm_head.weight:
        raise ValueError("Checkpoint loading did not preserve tied embeddings")
    return model.train()


def wrap_qwen3(model, world_size):
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig

    # Decoder layers are separate units; tied embedding/head belong to root.
    config = FSDPTurboConfig(distributed=DistributedConfig(
        data_parallel_size=1, fully_shard_parallel_size=world_size,
        tensor_parallel_size=1, expert_parallel_size=1,
        fsdp_plan=FSDPPlanConfig(
            apply_modules={"model.layers.{*}": {}}, fsdp_implementation="native",
            param_dtype="bf16", reduce_dtype="fp32", cpu_offload=False,
            num_to_forward_prefetch=0, num_to_backward_prefetch=0,
        ),
    ))
    return FSDPTurbo(config, model)


def causal_loss_sum(logits, input_ids, attention_mask):
    """Sum next-token CE over valid adjacent tokens; padding contributes zero."""
    valid = attention_mask[:, 1:].bool() & attention_mask[:, :-1].bool()
    labels = input_ids[:, 1:].masked_fill(~valid, -100)
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                           labels.reshape(-1), ignore_index=-100, reduction="sum"), valid.sum()


def globally_normalized_loss(loss_sum, global_tokens, world_size):
    """Compensate FSDP's mean gradient reduction for variable token counts."""
    if global_tokens <= 0:
        raise ValueError("A training batch must contain at least one valid next-token target")
    return loss_sum * (world_size / global_tokens)


def make_check_optimizer(parameters):
    """Fixed acceptance-test optimizer; production optimizer policy is future work."""
    return torch.optim.AdamW(parameters, lr=1e-4, betas=(0.9, 0.999), eps=1e-6,
                             weight_decay=0.01, foreach=False)
