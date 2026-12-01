"""Independent FSDP acceptance entry point; production train.py stays generic."""

import argparse
import os
import sys
from pathlib import Path


def parse_acceptance_args(argv=None):
    """Return shared Slime configuration plus a test-only, bounded check mode."""
    from slime.backends.fsdp_utils.arguments import add_fsdp_arguments, configure_random_source
    from slime.utils.arguments import get_slime_extra_args_provider, slime_validate_args

    argv = sys.argv[1:] if argv is None else list(argv)
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--check", choices=("init", "model", "grpo", "checkpoint", "online"))
    selection, _ = selector.parse_known_args(argv)
    parser = get_slime_extra_args_provider()(argparse.ArgumentParser(allow_abbrev=False))
    parser = add_fsdp_arguments(parser)
    parser.add_argument("--check", choices=("init", "model", "grpo", "checkpoint", "online"), required=True)
    parser.add_argument("--report", type=Path, required=True, help="Acceptance JSON output path")
    parser.add_argument("--checkpoint-save", type=Path, help="Fixed checkpoint check output root")
    parser.add_argument("--checkpoint-load", type=Path, help="Optional committed iter directory for checkpoint check")
    parser.set_defaults(num_rollout=0, rollout_batch_size=2, n_samples_per_prompt=4,
                        global_batch_size=8, advantage_estimator="grpo", kl_loss_coef=0.0,
                        fp16=False, bf16=True)
    if selection.check == "online":
        from slime.backends.sglang_utils.arguments import add_sglang_arguments

        parser = add_sglang_arguments(parser)
    args = parser.parse_args(argv)
    if args.fsdp_sync_train:
        raise ValueError("Use train.py for --fsdp-sync-train; the acceptance runner requires --check")
    # Compatibility fields remain private to the moved helpers, never registered
    # as backend CLI options or inspected by the production training actor.
    for mode in ("init", "model", "grpo", "checkpoint", "online"):
        setattr(args, "fsdp_init_only" if mode == "init" else f"fsdp_{mode}_check", args.check == mode)
    args.fsdp_init_report = args.report
    args.fsdp_checkpoint_save = args.checkpoint_save
    args.fsdp_checkpoint_load = args.checkpoint_load
    if args.fsdp_model_provider and args.custom_model_provider_path and args.fsdp_model_provider != args.custom_model_provider_path:
        raise ValueError("Select one FSDP model provider")
    args.fsdp_model_provider = args.fsdp_model_provider or args.custom_model_provider_path
    if args.fsdp_random_init:
        # The production source configurator only needs the live-startup bit to
        # request dummy serving weights; no production resume parser is called.
        args.fsdp_sync_train = args.fsdp_online_check
        configure_random_source(args)
        args.fsdp_sync_train = False
    elif args.fsdp_model_config is not None:
        raise ValueError("--fsdp-model-config is used with --fsdp-random-init")
    validate_acceptance_args(args)
    args.debug_train_only = not args.fsdp_online_check
    args, restore_plan = slime_validate_args(args)
    if args.fsdp_online_check:
        from slime.backends.sglang_utils.arguments import validate_args as validate_sglang_args

        validate_sglang_args(args)
    validate_acceptance_args(args)
    # Reuse the normal synchronous Ray/SGLang publication path. This is routing
    # state owned by this runner, not another production acceptance mode.
    args.fsdp_sync_train = args.fsdp_online_check
    return args, restore_plan


def validate_acceptance_args(args):
    """Keep fixed-fixture constraints outside the production backend parser."""
    from slime.backends.fsdp_utils.optimizer import optimizer_config
    from slime.backends.fsdp_utils.arguments import validate_policy_args

    optimizer = optimizer_config(args)
    if not isinstance(optimizer["kwargs"], dict):
        raise ValueError("--fsdp-optimizer-kwargs must be a JSON object")
    if set(optimizer["kwargs"]) & {"params", "lr", "weight_decay"}:
        raise ValueError("Set optimizer parameters, lr and weight decay through Slime options or parameter groups")
    if any(getattr(args, name, False) for name in ("fsdp_model_check", "fsdp_grpo_check", "fsdp_checkpoint_check")):
        if optimizer != {"type": "AdamW", "kwargs": {}, "param_groups": None, "provider": None}:
            raise ValueError("Fixed acceptance fixtures require the default AdamW optimizer configuration")

    model_check = getattr(args, "fsdp_model_check", False)
    grpo_check = getattr(args, "fsdp_grpo_check", False)
    online_check = getattr(args, "fsdp_online_check", False)
    checkpoint_check = getattr(args, "fsdp_checkpoint_check", False)
    if not args.fsdp_init_only and not model_check and not grpo_check and not online_check and not checkpoint_check:
        raise ValueError("Select one bounded acceptance check")
    if args.fsdp_init_report is None:
        raise ValueError("FSDP checks require --report")
    if model_check or grpo_check or online_check or checkpoint_check:
        if getattr(args, "fsdp_random_init", False):
            config = getattr(args, "fsdp_model_config", None)
            if not config or not Path(config).is_file():
                raise ValueError("Random initialization requires --fsdp-model-config")
        elif not args.hf_checkpoint or not (Path(args.hf_checkpoint) / "config.json").is_file():
            raise ValueError("Model acceptance requires a local --hf-checkpoint containing config.json")
    if model_check or grpo_check or online_check or checkpoint_check:
        # Only the fixed acceptance fixtures pin two training devices; the
        # production synchronous path sizes FSDP sharding from the runtime
        # world size (fully_shard_parallel_size == world size).
        if args.actor_num_gpus_per_node != 2:
            raise ValueError("FSDP acceptance checks require exactly two training devices")
    executable = Path(args.fsdp_python_executable)
    if not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("--fsdp-python-executable must name an absolute, executable Python path")
    if args.actor_num_nodes != 1 or args.actor_num_gpus_per_node < 1:
        raise ValueError("FSDP initialization currently requires one node and at least one training device")
    if args.num_gpus_per_node < args.actor_num_gpus_per_node:
        raise ValueError("--num-gpus-per-node must cover the training devices")
    if args.distributed_timeout_minutes <= 0:
        raise ValueError("--distributed-timeout-minutes must be positive")
    if (grpo_check or checkpoint_check) and args.advantage_estimator != "grpo":
        raise ValueError("The fixed GRPO and checkpoint fixtures require --advantage-estimator grpo")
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
    if grpo_check or online_check or checkpoint_check:
        validate_policy_args(args)
    checkpoint_save = getattr(args, "fsdp_checkpoint_save", None)
    checkpoint_load = getattr(args, "fsdp_checkpoint_load", None)
    if (checkpoint_save or checkpoint_load or checkpoint_check):
        if not checkpoint_check:
            raise ValueError("--checkpoint-save/--checkpoint-load require --check checkpoint")
        if not checkpoint_save:
            raise ValueError("Checkpoint check requires --checkpoint-save")
        if checkpoint_load and not (Path(checkpoint_load) / "COMMITTED.json").is_file():
            raise ValueError("--checkpoint-load must name a committed iter directory")
        if args.start_rollout_id not in (None, 0):
            raise ValueError("Checkpoint check owns rollout progress; do not override start-rollout-id")
        if args.use_rollout_logprobs:
            raise ValueError("Checkpoint fixture recomputes actor logprobs")
        if (args.rollout_batch_size, args.n_samples_per_prompt, args.global_batch_size, args.micro_batch_size) != (2, 4, 4, 2):
            raise ValueError("Checkpoint fixture requires batch sizes 2/4/4/2")
    if online_check:
        if args.update_weight_transport != "disk" or not args.update_weight_disk_dir:
            raise ValueError("FSDP online check requires disk weight transport and --update-weight-disk-dir")
        if not args.update_weight_disk_keep_files or args.flush_cache_interval != 1:
            raise ValueError("FSDP online check requires retained snapshots and flush-cache-interval=1")
        if args.num_rollout != 2 or not args.prompt_data or args.debug_train_only:
            raise ValueError("FSDP online check requires num-rollout=2, prompt-data and live serving")
        for name in ("rollout_external", "sglang_config", "update_weight_local_checkpoint_dir",
                     "custom_update_weight_post_write_path", "eval_interval", "save_interval", "ci_test",
                     "prefill_num_servers", "sglang_quantization", "use_rollout_logprobs"):
            if getattr(args, name, None):
                raise ValueError(f"{name} is not supported by the FSDP online check")
        if args.rollout_function_path != "slime.rollout.sglang_rollout.generate_rollout":
            raise ValueError("FSDP online check requires synchronous SGLang rollout")
        if args.rollout_top_k != -1 or args.sglang_dp_size != 1 or args.sglang_pp_size != 1:
            raise ValueError("FSDP online training requires untruncated sampling and TP-only serving")
        serving = args.rollout_num_gpus
        per_engine = args.rollout_num_gpus_per_engine
        if not serving or per_engine < 1 or serving % per_engine:
            raise ValueError("FSDP serving requires a positive number of devices divisible by --rollout-num-gpus-per-engine")
    if online_check:
        if args.rollout_num_gpus != 2 or args.rollout_num_gpus_per_engine != 2 or args.num_gpus_per_node != 4:
            raise ValueError("FSDP online check requires two training and two serving devices (one TP2 engine)")
    if grpo_check:
        if args.use_rollout_logprobs:
            raise ValueError("The fixed GRPO fixture recomputes actor logprobs")
        if (args.rollout_batch_size, args.n_samples_per_prompt, args.global_batch_size, args.micro_batch_size) != (2, 4, 4, 2):
            raise ValueError("The fixed GRPO fixture requires batch sizes 2/4/4/2")


def main(argv=None):
    import ray

    from slime.observability.logging_utils import configure_logger

    configure_logger()
    args, restore_plan = parse_acceptance_args(argv)
    # A reused cluster may have started before PYTHONPATH was set. Supply the
    # importable test adapter to this job and explicitly to training workers.
    roots = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
    inherited = args.train_env_vars.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    pythonpath = os.pathsep.join(roots + ([inherited] if inherited else []))
    args.train_env_vars = {**args.train_env_vars, "PYTHONPATH": pythonpath}
    owns_connection = not ray.is_initialized()
    if owns_connection:
        ray.init(address=os.environ.get("RAY_ADDRESS"), runtime_env={"env_vars": {"PYTHONPATH": pythonpath}})
    try:
        if args.check == "checkpoint":
            from .checkpoint_check import run_checkpoint_check

            return run_checkpoint_check(args)
        if args.check == "online":
            from .online_check import run_online_check

            return run_online_check(args, restore_plan)
        from .preflight import run_initialization_check

        return run_initialization_check(args)
    finally:
        if owns_connection:
            ray.shutdown()


if __name__ == "__main__":
    main()
