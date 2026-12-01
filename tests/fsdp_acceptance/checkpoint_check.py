"""Acceptance through real Slime actors: continuous versus recreated trainers."""

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import ray
import torch
from ray.util.placement_group import remove_placement_group

from slime.utils import accelerator


def tensor_digest(value):
    if hasattr(value, "to_local"):
        value = value.to_local()
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def state_probe(trainer, weight_version):
    from slime.backends.fsdp_utils.checkpoint import capture_rng, reshard, restore_rng

    reshard(trainer)
    state = capture_rng()
    # The probe samples each RNG stream without changing subsequent training.
    try:
        random_sample = {"python": [random.random() for _ in range(4)],
                         "numpy": np.random.random(4).tolist(), "torch": torch.rand(4).tolist(),
                         "device": torch.rand(4, device=accelerator.device()).cpu().tolist()}
    finally:
        restore_rng(state)
    model, optimizer = {}, {}
    for name, value in trainer.model.named_parameters():
        model[name] = tensor_digest(value)
        optimizer[name] = {key: tensor_digest(item) if isinstance(item, torch.Tensor) else item
                           for key, item in trainer.optimizer.state[value].items()}
    return {"pid": os.getpid(), "model": model, "optimizer": optimizer, "rng_samples": random_sample,
            "optimizer_steps": trainer.optimizer_steps, "last_rollout_id": trainer.last_rollout_id,
            "weight_version": weight_version}


def equal_state(left, right):
    checks = {key: left[key] == right[key] for key in
              ("model", "optimizer", "rng_samples", "optimizer_steps", "last_rollout_id", "weight_version")}
    if not all(checks.values()):
        raise AssertionError(f"Restored training state is not identical: {checks}")
    return checks


def run_checkpoint_check(args):
    from slime.data.batch_builder import BatchBuilder
    from slime.ray.placement_group import allocate_train_group, create_placement_groups
    from .grpo_fixture import fixed_samples
    from .test_actor import AcceptanceFSDPActor

    placements = group = None
    result = {"passed": False, "scope": "same-topology trainer continuation; fixed rollouts, no live serving or data cursor"}
    report = Path(args.fsdp_init_report)
    report.parent.mkdir(parents=True, exist_ok=True)
    original_load = args.fsdp_checkpoint_load
    try:
        placements = create_placement_groups(args)
        group = allocate_train_group(args, args.actor_num_nodes, args.actor_num_gpus_per_node, placements["actor"],
                                     actor_cls=AcceptanceFSDPActor)
        # Exercise nonzero version restoration independently of a live server.
        group._disk_weight_version = 7
        starts = group.create()
        if len(set(starts)) != 1:
            raise AssertionError("Ranks restored different rollout progress")
        start = starts[0]
        result["initial_start_rollout_id"] = start
        result["runtime"] = ray.get([actor.check_runtime.remote() for actor in group._actor_handlers], timeout=120)
        assert all(not item["forbidden_imports"] and not item["imports_before_provider"] for item in result["runtime"])
        builder = BatchBuilder(args)
        builder.train_parallel_config = {"dp_size": 2, "cp_size": 1, "vpp_size": 1,
                                         "microbatch_group_size_per_vp_stage": 1}
        refs = builder.split_by_dp(builder.convert(fixed_samples()))
        call = lambda method: ray.get([getattr(actor, method).remote() for actor in group._actor_handlers], timeout=1200)
        result["first_training"] = ray.get(group.async_train(start, refs), timeout=1200)
        before_save = call("checkpoint_probe")
        group.save_model(start, force_sync=True)
        saved = call("checkpoint_probe")
        result["save_preserves_state"] = [equal_state(a, b) for a, b in zip(before_save, saved, strict=True)]
        result["continuous_training"] = ray.get(group.async_train(start + 1, refs), timeout=1200)
        continuous = call("checkpoint_probe")
        call("shutdown")
        group.release()
        group.args.fsdp_checkpoint_load = Path(args.fsdp_checkpoint_save) / f"iter_{start:07d}"
        group._disk_weight_version = 0
        starts = group.create()
        assert starts == [start + 1] * 2
        restored = call("checkpoint_probe")
        result["restore_equal"] = [equal_state(a, b) for a, b in zip(saved, restored, strict=True)]
        assert all(a["pid"] != b["pid"] for a, b in zip(saved, restored, strict=True)), "Actors must be recreated"
        result["resumed_training"] = ray.get(group.async_train(start + 1, refs), timeout=1200)
        resumed = call("checkpoint_probe")
        result["continuation_equal"] = [equal_state(a, b) for a, b in zip(continuous, resumed, strict=True)]
        assert result["continuous_training"] == result["resumed_training"], "Training metrics differ after restore"
        # Exercise a second checkpoint after continuation, preserving the earlier one.
        group.save_model(start + 1, force_sync=True)
        result.update(saved=saved, restored=restored, continuous=continuous, resumed=resumed,
                      checkpoint=str(group.args.fsdp_checkpoint_load), next_rollout_id=start + 1,
                      recreated_actors=True, metrics_exact=True, tolerance=0, passed=True)
        result["shutdown"] = call("shutdown")
        print("FSDP_CHECKPOINT_CHECK_PASSED", json.dumps({key: value for key, value in result.items()
              if key not in {"saved", "restored", "continuous", "resumed"}}), flush=True)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report.write_text(json.dumps(result, indent=2) + "\n")
        args.fsdp_checkpoint_load = original_load
        if group is not None:
            group.release()
        if placements is not None:
            seen = set()
            for value in placements.values():
                if value is not None and value[0] is not None and value[0].id not in seen:
                    remove_placement_group(value[0])
                    seen.add(value[0].id)
