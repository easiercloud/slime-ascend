"""Driver-side disk publication without importing the training environment."""

import ray


def validate_acknowledgements(replies, versions, expected):
    if not replies or len(replies) != len(versions):
        raise RuntimeError("No complete serving acknowledgement")
    if any(not isinstance(reply, dict) or reply.get("success") is not True for reply in replies):
        raise RuntimeError(f"SGLang rejected weight reload: {replies}")
    if any(str(value) != str(expected) for value in versions):
        raise RuntimeError(f"Serving weight version mismatch: expected {expected}, got {versions}")


def publish_to_engines(group):
    if group._rollout_manager is None:
        raise ValueError("FSDP disk publication requires a rollout manager")
    expected = str(group._disk_weight_version + 1)
    engines, *_ = ray.get(group._rollout_manager.get_updatable_engines_and_lock.remote(), timeout=120)
    if not engines:
        raise RuntimeError("FSDP publication requires a live serving engine")
    exports = ray.get([actor.update_weights.remote() for actor in group._actor_handlers], timeout=1200)
    if any(item != exports[0] for item in exports) or exports[0]["weight_version"] != expected:
        raise RuntimeError("Training ranks disagree on exported snapshot")
    ray.get([engine.pause_generation.remote(mode="abort") for engine in engines], timeout=120)
    # On any failure leave engines paused: a partially updated fleet must not serve.
    ray.get([engine.flush_cache.remote() for engine in engines], timeout=120)
    replies = ray.get([engine.update_weights_from_disk.remote(
        model_path=exports[0]["path"], weight_version=expected, flush_cache=True,
        load_format="safetensors") for engine in engines], timeout=600)
    versions = ray.get([engine.get_weight_version.remote() for engine in engines], timeout=120)
    validate_acknowledgements(replies, versions, expected)
    ray.get([engine.continue_generation.remote() for engine in engines], timeout=120)
    return {**exports[0], "engine_versions": versions, "acknowledgements": replies}
