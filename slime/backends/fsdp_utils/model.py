"""Model loading and native FSDP2 through FSDPTurbo.

Provider and Transformers imports stay lazy to preserve the serving interpreter.
This module owns no rollout, checkpoint export or GRPO policy. Architecture
differences are dispatched on ``config.model_type`` via the small ``MODEL_SPECS``
registry, mirroring the Megatron backend's ``hf_to_megatron`` loader table.
"""

from pathlib import Path

# Per-architecture differences needed for the model milestone. The loader itself
# is architecture-agnostic (``AutoModelForCausalLM``); only the FSDP layer path
# and tied-embedding access vary. Models sharing a spec reuse the same entry.
_MODEL_SPECS = {
    "llama": {"layer_path": "model.layers.{*}", "tie": ("model.embed_tokens", "lm_head")},
    "qwen2": {"layer_path": "model.layers.{*}", "tie": ("model.embed_tokens", "lm_head")},
    "qwen3": {"layer_path": "model.layers.{*}", "tie": ("model.embed_tokens", "lm_head")},
}


def _resolve_spec(config):
    try:
        return _MODEL_SPECS[config.model_type]
    except KeyError as exc:
        raise ValueError(f"Unsupported HuggingFace model type: {config.model_type}") from exc


def tied_embeddings(model):
    """True when the decoder's input and output embeddings share storage."""
    embed_path, head_path = _resolve_spec(model.config)["tie"]
    embed = model
    for part in embed_path.split("."):
        embed = getattr(embed, part)
    head = model
    for part in head_path.split("."):
        head = getattr(head, part)
    return embed.weight is head.weight


def load_model(checkpoint, dtype):
    from transformers import AutoConfig, AutoModelForCausalLM

    checkpoint = Path(checkpoint)
    if not (checkpoint / "config.json").is_file():
        raise ValueError("Expected a local Hugging Face checkpoint with config.json")
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    _resolve_spec(config)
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
    if config.tie_word_embeddings and not tied_embeddings(model):
        raise ValueError("Checkpoint loading did not preserve tied embeddings")
    return model.train()


def wrap_model(model, world_size):
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig

    layer_path = _resolve_spec(model.config)["layer_path"]
    # Decoder layers are separate units; tied embedding/head belong to root.
    config = FSDPTurboConfig(distributed=DistributedConfig(
        data_parallel_size=1, fully_shard_parallel_size=world_size,
        tensor_parallel_size=1, expert_parallel_size=1,
        fsdp_plan=FSDPPlanConfig(
            apply_modules={layer_path: {}}, fsdp_implementation="native",
            param_dtype="bf16", reduce_dtype="fp32", cpu_offload=False,
            num_to_forward_prefetch=0, num_to_backward_prefetch=0,
        ),
    ))
    return FSDPTurbo(config, model)
