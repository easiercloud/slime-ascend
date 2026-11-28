"""Local HF causal-LM construction and the native FSDP2 policy used by FSDPTurbo."""

import json
from os import PathLike
from pathlib import Path


def _local_config_path(source, *, allow_named_json=False):
    path = Path(source) if source else None
    if path is not None and path.is_dir():
        path = path / "config.json"
    if path is None or not path.is_file():
        raise ValueError("Expected a local Hugging Face model source containing config.json")
    if path.name != "config.json" and not (allow_named_json and path.suffix == ".json"):
        raise ValueError("Expected a local Hugging Face model source containing config.json")
    return path


def tied_embeddings(model):
    """Return whether the HF input and output embeddings share one parameter."""
    embeddings = model.get_input_embeddings()
    head = model.get_output_embeddings()
    return embeddings is not None and head is not None and embeddings.weight is head.weight


def _validate_model(model, torch, dtype):
    if not isinstance(model, torch.nn.Module) or not hasattr(model, "config"):
        raise TypeError("The FSDP model provider must return an HF-compatible causal-LM module")
    config = model.config
    if getattr(config, "is_encoder_decoder", False):
        raise ValueError("FSDP training requires a decoder-only causal LM")
    if not isinstance(getattr(config, "vocab_size", None), int) or config.vocab_size <= 0:
        raise ValueError("The FSDP model must declare a positive vocabulary size")
    parameters = list(model.parameters())
    if not parameters or any(t.is_meta for t in (*parameters, *model.buffers())):
        raise ValueError("FSDP model construction must materialize every parameter and buffer")
    if dtype == torch.float32 and any(t.dtype != dtype for t in parameters):
        raise ValueError("FSDP training requires FP32 master parameters")
    if getattr(config, "tie_word_embeddings", False) and not tied_embeddings(model):
        raise ValueError("FSDP model construction did not preserve tied word embeddings")
    config.use_cache = False
    return model.train()


def load_model(args, dtype=None):
    """Construct a local pretrained or explicitly random-initialized causal LM.

    An optional provider function receives `config, *, checkpoint, dtype, seed`.
    Its checkpoint is a local directory for pretrained initialization and None
    for random initialization. The provider returns an unwrapped HF-compatible
    module. The legacy path-plus-dtype form remains valid for model fixtures.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    dtype = torch.float32 if dtype is None else dtype
    if isinstance(args, (str, PathLike)):
        checkpoint_source = args
        random_init, provider_path, seed = False, None, None
    else:
        checkpoint_source = getattr(args, "hf_checkpoint", None)
        random_init = getattr(args, "fsdp_random_init", False)
        provider_path = getattr(args, "fsdp_model_provider", None)
        seed = getattr(args, "seed", None)
    source = getattr(args, "fsdp_model_config", None) if random_init else checkpoint_source
    config_path = _local_config_path(source, allow_named_json=random_init)
    checkpoint = None if random_init else config_path.parent
    provider = None
    if provider_path:
        from slime.utils.misc import load_function

        provider = load_function(provider_path)
    if config_path.name == "config.json":
        config = AutoConfig.from_pretrained(config_path.parent, local_files_only=True, trust_remote_code=False)
    else:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("model_type"), str):
            raise ValueError("A standalone FSDP model config JSON must declare model_type")
        config = AutoConfig.for_model(payload.pop("model_type"), **payload)
    if getattr(config, "is_encoder_decoder", False):
        raise ValueError("FSDP training requires a decoder-only causal LM")
    config.use_cache = False

    if random_init:
        if type(seed) is not int:
            raise ValueError("Random FSDP model initialization requires an integer --seed")
        # All ranks build the same CPU parameters without changing their
        # subsequent training RNG streams.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            if provider:
                model = provider(config, checkpoint=None, dtype=torch.float32, seed=seed)
            else:
                model = AutoModelForCausalLM.from_config(
                    config, dtype=torch.float32, attn_implementation="eager", trust_remote_code=False
                )
        model = _validate_model(model, torch, torch.float32)
        if dtype != torch.float32:
            # Match FSDP's compute parameters in the unsharded oracle. Keep
            # constructor-created buffers (including RoPE frequencies) intact.
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.data = parameter.to(dtype=dtype)
        return model
    elif provider:
        model = provider(config, checkpoint=checkpoint, dtype=dtype, seed=seed)
    else:
        model, info = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            config=config,
            dtype=dtype,
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
            output_loading_info=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise ValueError(f"Incomplete checkpoint loading: {key}={info[key]}")
    return _validate_model(model, torch, dtype)


def _owning_unit(name, units):
    """Find the innermost selected FSDP module containing a named parameter."""
    prefix = name.rpartition(".")[0]
    while prefix and prefix not in units:
        prefix = prefix.rpartition(".")[0]
    return prefix


def _wrap_units(model, patterns=None, *, match=None):
    """Select concrete non-nested module paths for the FSDPTurbo plan."""
    from torch.nn import Module

    modules = {name: module for name, module in model.named_modules() if name}
    units = set()
    if patterns:
        patterns = (patterns,) if isinstance(patterns, str) else patterns
        for pattern in patterns:
            matched = {name for name in modules if match(pattern, name)}
            if not matched:
                raise ValueError(f"--fsdp-wrap-modules pattern {pattern!r} did not match a submodule")
            units.update(matched)
    else:
        class_names = set(getattr(model, "_no_split_modules", None) or ())
        for name, module in modules.items():
            if not _owning_unit(name, units) and any(cls.__name__ in class_names for cls in type(module).__mro__):
                units.add(name)
    if not units:
        raise ValueError("The model declares no FSDP wrap units; supply --fsdp-wrap-modules with decoder layer paths")
    for name in sorted(units):
        if _owning_unit(name, units):
            raise ValueError(f"Nested --fsdp-wrap-modules selections include {name!r}")
        if type(modules[name]).forward is Module.forward:
            raise ValueError(f"FSDP wrap unit {name!r} has no forward; select its callable layers")
    # Torch-native FSDP2 keeps shared parameters within a single ownership
    # group. The root owns untargeted embeddings and the LM head together.
    seen = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        first = seen.setdefault(id(parameter), name)
        if first != name and _owning_unit(first, units) != _owning_unit(name, units):
            raise ValueError(f"FSDP wrap units split a shared parameter between {first!r} and {name!r}")
    return [name for name in modules if name in units]


def wrap_model(model, world_size, args=None):
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig
    from fsdp_turbo.utils.str_match import module_name_match

    patterns = getattr(args, "fsdp_wrap_modules", None)
    units = _wrap_units(model, patterns, match=module_name_match)
    config = FSDPTurboConfig(
        distributed=DistributedConfig(
            data_parallel_size=1,
            fully_shard_parallel_size=world_size,
            tensor_parallel_size=1,
            expert_parallel_size=1,
            fsdp_plan=FSDPPlanConfig(
                apply_modules={name: {} for name in units},
                fsdp_implementation="native",
                param_dtype="bf16",
                reduce_dtype="fp32",
                cpu_offload=False,
                num_to_forward_prefetch=0,
                num_to_backward_prefetch=0,
            ),
        )
    )
    wrapped = FSDPTurbo(config, model)
    reshard_model(model)
    return wrapped


def reshard_model(model):
    """Return to FP32 DTensor masters after any no-grad FSDP2 forward."""
    import torch
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    modules = [module for module in model.modules() if isinstance(module, FSDPModule)]
    if not modules:
        return
    for module in reversed(modules):
        module.reshard()
    for name, parameter in model.named_parameters():
        if not isinstance(parameter, DTensor) or parameter.dtype != torch.float32:
            raise RuntimeError(f"FSDP parameter {name!r} did not return to its FP32 DTensor master")
    if getattr(getattr(model, "config", None), "tie_word_embeddings", False) and not tied_embeddings(model):
        raise RuntimeError("FSDP did not preserve tied word embeddings")
