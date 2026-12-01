"""Exercise the normal Slime placement and actor factory for staged checks."""

import importlib.metadata
import json
import sys

import ray
from ray.util.placement_group import remove_placement_group

from slime.ray.placement_group import create_placement_groups


@ray.remote(num_cpus=1)
class ServingEnvironmentProbe:
    """Verify that a default Ray worker keeps the serving interpreter."""

    def inspect(self):
        from sglang.srt.server_args import ServerArgs

        return {"python": sys.executable, "transformers": importlib.metadata.version("transformers"),
                "server_args": ServerArgs.__name__}


def run_initialization_check(args):
    """Initialize real training actors, check environment isolation, then release."""
    from slime.ray.placement_group import allocate_train_group
    from .test_actor import AcceptanceFSDPActor

    placements = None
    group = None
    serving = None
    try:
        placements = create_placement_groups(args)
        group = allocate_train_group(args, args.actor_num_nodes, args.actor_num_gpus_per_node,
                                     placements["actor"], actor_cls=AcceptanceFSDPActor)
        start_ids = group.create()
        ranks = ray.get([actor.check_runtime.remote() for actor in group._actor_handlers], timeout=120)
        serving = ServingEnvironmentProbe.remote()
        serving_state = ray.get(serving.inspect.remote(), timeout=120)
        assert all(item["python"] == args.fsdp_python_executable for item in ranks)
        assert all(not item["forbidden_imports"] for item in ranks), ranks
        assert all(not item["imports_before_provider"] for item in ranks), ranks
        assert len({item["device"] for item in ranks}) == len(ranks)
        assert serving_state["python"] == sys.executable
        assert start_ids == [args.start_rollout_id] * len(ranks)
        models = None
        if args.fsdp_model_check:
            models = ray.get([actor.check_model.remote() for actor in group._actor_handlers], timeout=900)
        grpo = None
        if args.fsdp_grpo_check:
            from .grpo_fixture import run_grpo_check
            grpo = run_grpo_check(args, group)
        shutdown = ray.get([actor.shutdown.remote() for actor in group._actor_handlers], timeout=60)
        assert all(not item["distributed_initialized"] for item in shutdown)
        result = {"passed": True, "scope": "actor initialization only; no model loaded or generation run",
                  "ranks": ranks, "serving_environment": serving_state, "shutdown": shutdown}
        if models is not None:
            result.update(passed=all(item["passed"] for item in models),
                          scope="Causal LM masked CE forward/backward/AdamW validation",
                          models=models)
        if grpo is not None:
            result.update(passed=all(item["validation"]["passed"] for item in grpo["ranks"]),
                          scope="Fixed rollout BatchBuilder/object-store/actor.train GRPO validation; no generation or weight publication",
                          grpo=grpo)
        args.fsdp_init_report.parent.mkdir(parents=True, exist_ok=True)
        args.fsdp_init_report.write_text(json.dumps(result, indent=2) + "\n")
        if not result["passed"]:
            raise RuntimeError(f"FSDP numerical checks failed; see {args.fsdp_init_report}")
        marker = "FSDP_MODEL_CHECK_PASSED" if models is not None else "FSDP_ACTOR_INITIALIZATION_PASSED"
        if grpo is not None:
            marker = "FSDP_GRPO_CHECK_PASSED"
        print(marker, json.dumps(result), flush=True)
    finally:
        if group is not None:
            group.release()
        if serving is not None:
            ray.kill(serving, no_restart=True)
        if placements is not None:
            removed = set()
            for value in placements.values():
                if value is None:
                    continue
                placement = value[0]
                if placement is not None and placement.id not in removed:
                    remove_placement_group(placement)
                    removed.add(placement.id)
