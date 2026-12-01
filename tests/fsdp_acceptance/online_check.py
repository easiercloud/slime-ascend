"""Bounded 2+2 NPU integration check using Slime's real rollout manager."""

import json
import math
from pathlib import Path

import ray
import requests


def probe_policy(url, input_ids):
    response = requests.post(url + "/generate", json={
        "input_ids": input_ids, "sampling_params": {"temperature": 0, "max_new_tokens": 1},
        "return_logprob": True, "logprob_start_len": 0,
    }, timeout=120)
    response.raise_for_status()
    result = response.json()
    entries = result["meta_info"]["input_token_logprobs"]
    values = [float(item[0]) for item in entries if item[0] is not None]
    if not values or not all(math.isfinite(value) for value in values):
        raise RuntimeError("Serving returned no finite fixed-input log probabilities")
    return {"input_ids": input_ids, "log_probs": values, "response": result}


def run_online_check(args, restore_plan):
    from transformers import AutoTokenizer

    from slime.observability.logging_utils import finish_tracking, init_tracking
    from slime.ray.placement_group import create_rollout_manager, create_training_models
    from slime.utils.data import process_rollout_data
    from .test_actor import AcceptanceFSDPActor

    startup = group = None
    result = {"passed": False, "scope": "Qwen3 FSDPTurbo two-rollout GRPO and full disk publication",
              "publications": [], "rollouts": []}
    report_path = Path(args.fsdp_init_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        init_tracking(args)
        startup = create_rollout_manager(args, restore_plan=restore_plan)
        args, manager = startup.args, startup.manager
        group, critic = create_training_models(args, startup.placements, manager, actor_cls=AcceptanceFSDPActor)
        assert critic is None
        result["runtime"] = ray.get([actor.check_runtime.remote() for actor in group._actor_handlers], timeout=120)
        assert all(not item["forbidden_imports"] and not item["imports_before_provider"] for item in result["runtime"])
        result["publications"].append(group.update_weights())
        ray.get(manager.training_ready.remote(), timeout=120)
        engines, *_ = ray.get(manager.get_updatable_engines_and_lock.remote(), timeout=120)
        assert len(engines) == 1
        url = ray.get(engines[0].get_url.remote(), timeout=120)
        tokenizer = AutoTokenizer.from_pretrained(args.hf_checkpoint, local_files_only=True)
        probe_ids = tokenizer.encode("The capital of France is Paris. Two plus two equals four.")
        probes = [probe_policy(url, probe_ids)]
        for rollout_id in range(2):
            refs = ray.get(manager.generate.remote(rollout_id), timeout=600)
            data = [process_rollout_data(refs, rank, 2) for rank in range(2)]
            rewards = [float(value) for rank in data for value in rank["rewards"]]
            if not any(value != 0 for value in rewards):
                raise RuntimeError("Generated batch has zero GRPO advantages; cannot validate a policy update")
            training = ray.get(group.async_train(rollout_id, refs), timeout=1200)
            if not all(any(step["grad_norm"] > 0 for step in rank["steps"]) for rank in training):
                raise RuntimeError("Real rollout produced no policy gradient")
            ray.get(manager.training_completed.remote(rollout_id), timeout=120)
            paused = ray.get(manager.pause_rollout_admission.remote(), timeout=120)
            publication = group.update_weights()
            if publication["sha256"] == result["publications"][-1]["sha256"]:
                raise RuntimeError("GRPO did not change BF16 inference weights")
            result["publications"].append(publication)
            probes.append(probe_policy(url, probe_ids))
            if str(probes[-1]["response"]["meta_info"]["weight_version"]) != publication["weight_version"]:
                raise RuntimeError("Generation response used the wrong weight version")
            delta = max(abs(a - b) for a, b in zip(probes[-1]["log_probs"], probes[-2]["log_probs"], strict=True))
            if delta <= 1e-6:
                raise RuntimeError("Serving fixed-input probabilities did not change after publication")
            result["rollouts"].append({"rollout_id": rollout_id,
                "normalized_rewards": rewards, "training": training,
                "raw_rewards": [rank["local_raw_reward"] for rank in data],
                "generated_response_lengths": [rank["response_lengths"] for rank in data],
                "serving_logprob_max_change": delta})
            if rollout_id == 0:
                ray.get(manager.resume_rollout_admission.remote(paused), timeout=120)
        result["probes"] = probes
        result["shutdown"] = ray.get([actor.shutdown.remote() for actor in group._actor_handlers], timeout=120)
        result["passed"] = True
        print("FSDP_ONLINE_CHECK_PASSED", json.dumps(result), flush=True)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report_path.write_text(json.dumps(result, indent=2) + "\n")
        if group is not None:
            group.release()
        if startup is not None:
            # This check is not resumable; dispose its own engines even on failure.
            startup.close(failed=False)
        finish_tracking(args)
