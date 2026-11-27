"""Parse FSDP configuration without importing the Megatron stack."""

import argparse
import os
from pathlib import Path


def validate_fsdp_args(args):
    """Reject features that have not yet been integrated with this backend."""
    model_check = getattr(args, "fsdp_model_check", False)
    if not args.fsdp_init_only and not model_check:
        raise ValueError("Choose --fsdp-init-only or --fsdp-model-check; GRPO training is not implemented yet")
    if args.fsdp_init_report is None:
        raise ValueError("FSDP checks require --fsdp-init-report")
    if model_check:
        if args.actor_num_gpus_per_node != 2:
            raise ValueError("--fsdp-model-check requires exactly two training devices")
        if not args.hf_checkpoint or not (Path(args.hf_checkpoint) / "config.json").is_file():
            raise ValueError("--fsdp-model-check requires a local --hf-checkpoint containing config.json")
    executable = Path(args.fsdp_python_executable)
    if not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("--fsdp-python-executable must name an absolute, executable Python path")
    if args.actor_num_nodes != 1 or args.actor_num_gpus_per_node < 1:
        raise ValueError("FSDP initialization currently requires one node and at least one training device")
    if args.num_gpus_per_node < args.actor_num_gpus_per_node:
        raise ValueError("--num-gpus-per-node must cover the training devices")
    if args.distributed_timeout_minutes <= 0:
        raise ValueError("--distributed-timeout-minutes must be positive")
    if args.advantage_estimator != "grpo":
        raise ValueError("FSDP currently supports only --advantage-estimator grpo")
    for name in (
        "colocate", "offload", "offload_train", "offload_rollout", "release_train",
        "use_opd", "use_kl_loss", "kl_coef", "kl_loss_coef", "ref_load", "megatron_config_path",
        "use_routing_replay", "use_rollout_routing_replay", "enable_mtp_training", "use_fault_tolerance",
        "debug_rollout_only", "load", "save", "save_hf", "custom_config_path", "load_debug_rollout_data",
    ):
        if getattr(args, name, None):
            raise ValueError(f"--{name.replace('_', '-')} is not supported by the FSDP initialization stage")
    if args.rollout_data_transport != "object-store":
        raise ValueError("FSDP currently requires --rollout-data-transport object-store")
    if args.update_weight_mode != "full":
        raise ValueError("FSDP currently supports only full weight updates")


def parse_fsdp_args(extra_args_provider):
    """Build the shared Slime arguments and explicitly owned FSDP options."""
    from slime.utils.arguments import slime_validate_args

    parser = extra_args_provider(argparse.ArgumentParser(allow_abbrev=False))
    parser.add_argument("--train-backend", choices=["fsdp"], default="fsdp")
    parser.add_argument("--fsdp-provider", choices=["fsdpturbo"], default="fsdpturbo")
    parser.add_argument("--fsdp-python-executable", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fsdp-init-only", action="store_true")
    mode.add_argument("--fsdp-model-check", action="store_true",
                      help="Validate Qwen3 loading, sharding, backward and a fixed AdamW step; no GRPO")
    parser.add_argument("--fsdp-init-report", type=Path)
    parser.add_argument("--debug-train-only", action="store_true")
    parser.add_argument("--debug-rollout-only", action="store_true")
    parser.add_argument("--load-debug-rollout-data")
    parser.set_defaults(num_rollout=0, rollout_batch_size=2, n_samples_per_prompt=4,
                        global_batch_size=8, advantage_estimator="grpo", kl_loss_coef=0.0)
    args = parser.parse_args()
    validate_fsdp_args(args)
    # The initialization check owns no rollout engines or checkpoint state.
    args.debug_train_only = True
    args, restore_plan = slime_validate_args(args)
    validate_fsdp_args(args)
    return args, restore_plan
