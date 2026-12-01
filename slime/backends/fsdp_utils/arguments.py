"""Parse FSDP configuration without importing the Megatron stack."""

import argparse
import json
import math
import os
import sys
from pathlib import Path


def validate_fsdp_args(args):
    """Validate the supported production training path, without acceptance modes."""
    from .optimizer import optimizer_config

    if not args.fsdp_sync_train:
        raise ValueError("FSDP training requires --fsdp-sync-train")
    optimizer = optimizer_config(args)
    if not isinstance(optimizer["kwargs"], dict):
        raise ValueError("--fsdp-optimizer-kwargs must be a JSON object")
    if set(optimizer["kwargs"]) & {"params", "lr", "weight_decay"}:
        raise ValueError("Set optimizer parameters, lr and weight decay through Slime options or parameter groups")
    if getattr(args, "fsdp_random_init", False):
        config = getattr(args, "fsdp_model_config", None)
        if not config or not Path(config).is_file():
            raise ValueError("Random initialization requires --fsdp-model-config")
    elif not args.hf_checkpoint or not (Path(args.hf_checkpoint) / "config.json").is_file():
        raise ValueError("FSDP training requires a local --hf-checkpoint containing config.json")
    executable = Path(args.fsdp_python_executable)
    if not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("--fsdp-python-executable must name an absolute, executable Python path")
    if args.actor_num_nodes != 1 or args.actor_num_gpus_per_node < 1:
        raise ValueError("FSDP training currently requires one node and at least one training device")
    if args.num_gpus_per_node < args.actor_num_gpus_per_node:
        raise ValueError("--num-gpus-per-node must cover the training devices")
    if args.distributed_timeout_minutes <= 0:
        raise ValueError("--distributed-timeout-minutes must be positive")
    for name in (
        "colocate", "offload", "offload_train", "offload_rollout", "release_train",
        "use_opd", "use_kl_loss", "kl_coef", "kl_loss_coef", "ref_load", "megatron_config_path",
        "use_routing_replay", "use_rollout_routing_replay", "enable_mtp_training", "use_fault_tolerance",
        "debug_rollout_only", "save_hf", "custom_config_path", "load_debug_rollout_data",
    ):
        if getattr(args, name, None):
            raise ValueError(f"--{name.replace('_', '-')} is not supported by FSDP training")
    if args.rollout_data_transport != "object-store":
        raise ValueError("FSDP currently requires --rollout-data-transport object-store")
    if args.update_weight_mode != "full":
        raise ValueError("FSDP currently supports only full weight updates")
    validate_policy_args(args)
    if args.update_weight_transport != "disk" or not args.update_weight_disk_dir:
        raise ValueError("FSDP training requires disk weight transport and --update-weight-disk-dir")
    if not args.update_weight_disk_keep_files or args.flush_cache_interval != 1:
        raise ValueError("FSDP training requires retained snapshots and flush-cache-interval=1")
    if not args.prompt_data or args.debug_train_only:
        raise ValueError("FSDP training requires prompt-data and live serving")
    for name in ("rollout_external", "sglang_config", "update_weight_local_checkpoint_dir",
                 "custom_update_weight_post_write_path", "eval_interval", "ci_test",
                 "prefill_num_servers", "sglang_quantization", "use_rollout_logprobs"):
        if getattr(args, name, None):
            raise ValueError(f"{name} is not supported by FSDP training")
    if args.rollout_function_path != "slime.rollout.sglang_rollout.generate_rollout":
        raise ValueError("FSDP training requires synchronous SGLang rollout")
    if args.rollout_top_k != -1 or args.sglang_dp_size != 1 or args.sglang_pp_size != 1:
        raise ValueError("FSDP training requires untruncated sampling and TP-only serving")
    serving, per_engine = args.rollout_num_gpus, args.rollout_num_gpus_per_engine
    if not serving or per_engine < 1 or serving % per_engine:
        raise ValueError("FSDP serving requires a positive number of devices divisible by --rollout-num-gpus-per-engine")
    if not args.save or not args.save_interval or args.save_interval < 1 or not args.num_rollout or args.num_rollout < 1:
        raise ValueError("FSDP synchronous training requires --save, positive --save-interval and --num-rollout")
    if not Path(args.prompt_data).is_file():
        raise ValueError("FSDP synchronous resume requires one local prompt-data file")
    if args.data_source_path not in (None, "slime.data.data_source.RolloutDataSourceWithBuffer"):
        raise ValueError("FSDP synchronous resume requires the built-in data source")
    if args.over_sampling_batch_size not in (None, args.rollout_batch_size):
        raise ValueError("FSDP synchronous resume requires over-sampling-batch-size=rollout-batch-size")
    for name in ("partial_rollout", "dynamic_sampling_filter_path", "custom_generate_function_path",
                 "custom_rm_path", "custom_rollout_function_path", "rollout_sample_filter_path", "buffer_filter_path",
                 "rollout_sample_hook_path", "multimodal_keys", "use_critic", "no_load_optim", "no_load_rng", "no_save_optim", "no_save_rng"):
        if getattr(args, name, None):
            raise ValueError(f"{name} is not supported by FSDP synchronous resume")


def validate_policy_args(args):
    from slime.utils.ppo_utils import get_pg_loss_type
    for name in (
        "entropy_coef", "normalize_advantages", "calculate_per_token_loss", "use_tis",
        "use_opsm", "get_mismatch_metrics", "use_score_centering", "use_dynamic_batch_size",
        "use_rollout_entropy", "reset_optimizer_states", "use_stateless_adam",
        "custom_loss_function_path", "custom_advantage_function_path",
        "custom_tis_function_path", "custom_pg_loss_reducer_function_path",
        "custom_reward_post_process_path", "custom_convert_samples_to_train_data_path",
    ):
        if getattr(args, name, None):
            raise ValueError(f"--{name.replace('_', '-')} is not supported by the FSDP policy trainer")
    estimator = args.advantage_estimator
    expected = {"grpo": "ppo", "gspo": "ppo", "cispo": "cispo"}
    if estimator not in expected or args.loss_type != "policy_loss" or get_pg_loss_type(args) != expected[estimator]:
        raise ValueError("FSDP policy_loss supports GRPO, GSPO and CISPO with their Slime policy objectives")
    if not args.compute_advantages_and_returns or not args.rewards_normalization:
        raise ValueError("FSDP GRPO requires BatchBuilder reward normalization and advantage computation")
    if args.rollout_top_p != 1.0:
        raise ValueError("FSDP GRPO currently requires --rollout-top-p 1")
    for name in ("lr", "rollout_temperature", "fsdp_adam_eps"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("eps_clip", "clip_grad", "fsdp_weight_decay"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if estimator != "cispo" and args.eps_clip > 1:
        raise ValueError("eps_clip must not exceed 1")
    if args.eps_clip_high is not None and (not math.isfinite(args.eps_clip_high) or args.eps_clip_high < 0):
        raise ValueError("eps_clip_high must be finite and nonnegative")
    if args.eps_clip_c is not None and (not math.isfinite(args.eps_clip_c) or args.eps_clip_c <= 1):
        raise ValueError("eps_clip_c must be finite and greater than 1")
    for name in ("fsdp_adam_beta1", "fsdp_adam_beta2"):
        if not 0 <= getattr(args, name) < 1:
            raise ValueError(f"{name} must be in [0, 1)")


def add_fsdp_arguments(parser):
    """Register only production model, optimizer and training options."""
    parser.add_argument("--train-backend", choices=["fsdp"], default="fsdp")
    parser.add_argument("--fsdp-provider", choices=["fsdpturbo"], default="fsdpturbo")
    parser.add_argument("--ckpt-step", type=int, help="Explicit saved rollout ID for synchronous resume")
    parser.add_argument("--fsdp-python-executable", default=sys.executable)
    parser.add_argument("--fsdp-random-init", action="store_true",
                        help="Create initial parameters from --fsdp-model-config instead of loading HF weights")
    parser.add_argument("--fsdp-model-config", type=Path,
                        help="Local HF model JSON or its directory for random initialization")
    parser.add_argument("--fsdp-model-provider", help="Import path of a custom FSDP model provider")
    parser.add_argument("--fsdp-wrap-modules", nargs="+", help="FSDPTurbo module paths to shard separately")
    parser.add_argument("--fsdp-sync-train", action="store_true",
                        help="Run synchronous policy training with joint trainer/data checkpoints")
    parser.add_argument("--fsdp-optimizer-type", default="AdamW",
                        help="Optimizer source passed to FSDPTurbo OptimizerFactory (torch.optim or registered name)")
    parser.add_argument("--fsdp-optimizer-kwargs", type=json.loads, default=None,
                        help="JSON constructor kwargs overriding optimizer-specific defaults; Slime owns lr and groups")
    parser.add_argument("--fsdp-optimizer-param-groups",
                        help="Optional function(model, args) returning torch optimizer parameter groups")
    parser.add_argument("--fsdp-optimizer-provider",
                        help="Optional constructor(param_groups, **kwargs) passed to Turbo as custom_fn")
    parser.add_argument("--fsdp-adam-beta1", type=float, default=0.9)
    parser.add_argument("--fsdp-adam-beta2", type=float, default=0.999)
    parser.add_argument("--fsdp-adam-eps", type=float, default=1e-6)
    parser.add_argument("--fsdp-weight-decay", type=float, default=0.01)
    parser.add_argument("--debug-train-only", action="store_true")
    parser.add_argument("--debug-rollout-only", action="store_true")
    parser.add_argument("--load-debug-rollout-data")
    parser.set_defaults(num_rollout=0, rollout_batch_size=2, n_samples_per_prompt=4,
                        global_batch_size=8, advantage_estimator="grpo", kl_loss_coef=0.0,
                        fp16=False, bf16=True)
    return parser


def parse_fsdp_args(extra_args_provider):
    """Parse the normal synchronous training entry independently of Megatron."""
    from slime.utils.arguments import slime_validate_args

    parser = add_fsdp_arguments(extra_args_provider(argparse.ArgumentParser(allow_abbrev=False)))
    if "--fsdp-sync-train" in sys.argv:
        from slime.backends.sglang_utils.arguments import add_sglang_arguments

        parser = add_sglang_arguments(parser)
    args = parser.parse_args()
    if args.fsdp_model_provider and args.custom_model_provider_path and args.fsdp_model_provider != args.custom_model_provider_path:
        raise ValueError("Select one FSDP model provider")
    args.fsdp_model_provider = args.fsdp_model_provider or args.custom_model_provider_path
    if args.fsdp_random_init:
        configure_random_source(args)
    elif args.fsdp_model_config is not None:
        raise ValueError("--fsdp-model-config is used with --fsdp-random-init")
    requested_start = args.start_rollout_id
    validate_fsdp_args(args)
    args.debug_train_only = False
    args, restore_plan = slime_validate_args(args)
    from slime.backends.sglang_utils.arguments import validate_args as validate_sglang_args

    validate_sglang_args(args)
    validate_fsdp_args(args)
    from .resume import resolve

    args.start_rollout_id = requested_start
    resolve(args)
    return args, restore_plan


def configure_random_source(args):
    if args.fsdp_model_config is None:
        raise ValueError("--fsdp-random-init requires --fsdp-model-config")
    config = args.fsdp_model_config.expanduser().resolve()
    if config.is_dir():
        config /= "config.json"
    if not config.is_file():
        raise ValueError(f"Missing HF model configuration: {config}")
    args.fsdp_model_config = config
    if args.fsdp_sync_train:
        # Slime creates SGLang engines before the trainer's initial publication.
        # Dummy initialization needs only matching config/tokenizer assets.
        if config.name != "config.json" or (args.hf_checkpoint and Path(args.hf_checkpoint).resolve() != config.parent):
            raise ValueError("Online random initialization needs config.json in the local HF tokenizer asset directory")
        args.hf_checkpoint = str(config.parent)
        args.sglang_load_format = "dummy"
