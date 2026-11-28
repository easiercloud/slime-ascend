"""Publish HF inference snapshots, not resumable optimizer checkpoints."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from slime.utils.distributed_utils import get_gloo_group

from .model import reshard_model, tied_embeddings

def root_action(action):
    """Propagate rank-zero filesystem failures before the next model collective."""
    result = [None]
    if dist.get_rank() == 0:
        try:
            result[0] = {"value": action()}
        except Exception as exc:
            result[0] = {"error": f"{type(exc).__name__}: {exc}"}
    dist.broadcast_object_list(result, src=0, group=get_gloo_group())
    if "error" in result[0]:
        raise RuntimeError(f"HF weight publication failed: {result[0]['error']}")
    return result[0]["value"]


def write_snapshot(model, state, source, destination, version, optimizer_steps):
    """A sibling temporary directory becomes visible only after a complete write."""
    from safetensors.torch import save_file

    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing snapshot: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        # Explicit cloning handles the tied embedding/head safetensors alias.
        state = {name: tensor.contiguous().clone() for name, tensor in state.items()}
        if getattr(model.config, "tie_word_embeddings", False):
            if not tied_embeddings(model):
                raise ValueError("Model lost its tied input and output embeddings")
            shared = model.get_input_embeddings().weight
            names = [name for name, parameter in model.named_parameters(remove_duplicate=False) if parameter is shared]
            if not names or any(not torch.equal(state[names[0]], state[name]) for name in names[1:]):
                raise ValueError("Export lost tied embedding/head equality")
        save_file(state, str(temporary / "model.safetensors"), metadata={"format": "pt"})
        model.config.save_pretrained(temporary)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                     "generation_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
                     "tokenizer.model", "spiece.model", "added_tokens.json"):
            path = Path(source) / name
            if path.is_file():
                shutil.copyfile(path, temporary / name)
        with (temporary / "model.safetensors").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report = {"weight_version": str(version), "optimizer_steps": optimizer_steps,
                  "sha256": digest, "tensor_count": len(state), "dtype": "bfloat16",
                  "path": str(destination), "resumable_training_checkpoint": False}
        (temporary / "fsdp-publication.json").write_text(json.dumps(report, indent=2) + "\n")
        temporary.rename(destination)
        return report
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


@torch.no_grad()
def export_weights(trainer, version):
    model, args = trainer.model, trainer.args
    target = Path(args.update_weight_disk_dir) / f"weight_v{version:06d}"
    root_action(lambda: _check_destination(target))
    reshard_model(model)
    state = {}
    # All ranks take part in each gather. Only rank zero retains CPU tensors.
    # Keep HF names unchanged, as in Miles' FSDP HF weight iterator.
    for name, value in model.state_dict().items():
        full = value.full_tensor() if isinstance(value, DTensor) else value
        if dist.get_rank() == 0:
            dtype = torch.bfloat16 if full.is_floating_point() else full.dtype
            state[name] = full.to(dtype=dtype, device="cpu").clone()
        del full
    return root_action(lambda: write_snapshot(model, state, args.hf_checkpoint, target,
                                              version, trainer.optimizer_steps))


def _check_destination(target):
    if target.exists():
        raise FileExistsError(f"Snapshot already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
