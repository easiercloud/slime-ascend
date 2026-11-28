"""Dense response policy loss for the FSDP backend."""

import math

import torch
import torch.nn.functional as F

from slime.utils.ppo_utils import (
    compute_cispo_loss,
    compute_gspo_kl,
    compute_policy_loss,
    get_grpo_returns,
    get_pg_loss_type,
)


def validate_batch(data, vocab_size):
    """Validate BatchBuilder's DP-local view before distributed model execution."""
    required = ("tokens", "response_lengths", "total_lengths", "loss_masks", "rewards",
                "rollout_ids", "rollout_mask_sums", "partition", "micro_batch_indices",
                "num_microbatches", "global_batch_sizes")
    for key in required:
        if key not in data:
            raise ValueError(f"Missing rollout field: {key}")
    n = len(data["tokens"])
    if not n:
        raise ValueError("Every training rank must receive samples")
    for key in required[:8]:
        if len(data[key]) != n:
            raise ValueError(f"Unaligned rollout field: {key}")
    for key in ("multimodal_train_inputs", "teacher_log_probs", "rollout_routed_experts",
                "rollout_top_p_token_ids", "rollout_top_p_token_offsets"):
        if key in data:
            raise ValueError(f"Unsupported FSDP policy payload: {key}")
    for i in range(n):
        tokens, mask = torch.as_tensor(data["tokens"][i]), torch.as_tensor(data["loss_masks"][i])
        length, response = data["total_lengths"][i], data["response_lengths"][i]
        if not isinstance(length, int) or not isinstance(response, int):
            raise ValueError("Sequence and response lengths must be integers")
        if not isinstance(data["rollout_ids"][i], int) or not isinstance(data["partition"][i], int):
            raise ValueError("Rollout IDs and partition indices must be integers")
        if tokens.ndim != 1 or tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("Tokens must be one-dimensional integer arrays")
        if len(tokens) != length or not 0 <= response < length:
            raise ValueError("Response length must leave at least one prompt token")
        if int(tokens.min()) < 0 or int(tokens.max()) >= vocab_size:
            raise ValueError("Token ID outside model vocabulary")
        if mask.ndim != 1 or mask.numel() != response or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Loss masks must be binary and response-aligned")
        if not math.isfinite(float(data["rewards"][i])):
            raise ValueError("Rewards must be finite")
        denominator = float(data["rollout_mask_sums"][i])
        if not math.isfinite(denominator) or denominator < mask.sum().item():
            raise ValueError("Invalid whole-rollout loss-mask denominator")
    if "rollout_log_probs" in data:
        if len(data["rollout_log_probs"]) != n:
            raise ValueError("Unaligned rollout log probabilities")
        for old, length in zip(data["rollout_log_probs"], data["response_lengths"], strict=True):
            old = torch.as_tensor(old)
            if old.ndim != 1 or old.numel() != length or not torch.isfinite(old).all():
                raise ValueError("Rollout log probabilities must be finite and response-aligned")
    counts, sizes = data["num_microbatches"], data["global_batch_sizes"]
    if not counts or len(counts) != len(sizes) or any(not isinstance(x, int) or x <= 0 for x in [*counts, *sizes]):
        raise ValueError("Invalid optimizer-step schedule")
    microbatches = data["micro_batch_indices"]
    if len(microbatches) != sum(counts) or any(not mb for mb in microbatches):
        raise ValueError("Invalid microbatch schedule")
    flat = [i for mb in microbatches for i in mb]
    if any(not isinstance(i, int) for i in flat) or sorted(flat) != list(range(n)):
        raise ValueError("Microbatch schedule must consume each local sample exactly once")
    if len(data["partition"]) != n or len(set(data["partition"])) != n:
        raise ValueError("Invalid global sample partition")


def collate(data, indices, device):
    """Right-pad independent sequences; use attention masks for HF eager attention."""
    lengths = [data["total_lengths"][i] for i in indices]
    ids = torch.zeros((len(indices), max(lengths)), dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    for row, (i, length) in enumerate(zip(indices, lengths, strict=True)):
        ids[row, :length] = torch.as_tensor(data["tokens"][i], device=device, dtype=torch.long)
        attention[row, :length] = 1
    return {"input_ids": ids, "attention_mask": attention, "use_cache": False}


def response_log_probs(logits, input_ids, lengths, response_lengths, temperature):
    """The first response target is predicted at prompt_length-1, including EOS."""
    result = []
    for row, (length, response) in enumerate(zip(lengths, response_lengths, strict=True)):
        prompt = length - response
        rows = logits[row, prompt - 1:length - 1].float() / temperature
        targets = input_ids[row, prompt:length]
        result.append(-F.cross_entropy(rows, targets, reduction="none"))
    return result


def clipped_policy_loss(new, old, advantage, clip_low, clip_high, dual_clip=None, *,
                        sequence_mask=None, pg_loss_type="ppo"):
    """Use Slime's token ratio or GSPO's masked ratio over the complete response."""
    old = old.detach()
    advantage = torch.as_tensor(advantage, dtype=new.dtype, device=new.device).detach()
    if sequence_mask is None:
        log_ratio = old - new
    else:
        log_ratio = compute_gspo_kl([new], [old], [new], [sequence_mask])
    if pg_loss_type == "ppo":
        loss, clipped = compute_policy_loss(log_ratio, advantage, clip_low, clip_high, dual_clip)
    elif pg_loss_type == "cispo":
        loss, clipped = compute_cispo_loss(log_ratio, new, advantage, clip_low, clip_high)
    else:
        raise ValueError(f"Unsupported FSDP policy loss type: {pg_loss_type}")
    return loss, clipped, log_ratio


def microbatch_loss(args, data, indices, new_log_probs, old_log_probs):
    """Sum each segment's share of its rollout mean; caller scales for DP/step."""
    loss = sum(log_probs.sum() * 0 for log_probs in new_log_probs)
    metrics = loss.detach().new_zeros(3)
    pg_loss_type = get_pg_loss_type(args)
    sequence_ratio = args.advantage_estimator == "gspo"
    # BatchBuilder has normalized each reward over the complete prompt group.
    rewards = loss.new_tensor([data["rewards"][i] for i in indices])
    advantages = get_grpo_returns(rewards, new_log_probs)
    for i, new, advantage in zip(indices, new_log_probs, advantages, strict=True):
        old = old_log_probs[i].to(device=new.device, dtype=torch.float32)
        mask = torch.as_tensor(data["loss_masks"][i], device=new.device, dtype=torch.float32)
        values, clipped, kl = clipped_policy_loss(
            new, old, advantage, args.eps_clip, args.eps_clip_high, args.eps_clip_c,
            sequence_mask=mask if sequence_ratio else None, pg_loss_type=pg_loss_type,
        )
        denominator = max(float(data["rollout_mask_sums"][i]), 1.0)
        term = (values * mask).sum() / denominator
        loss = loss + term
        metrics += torch.stack((term.detach(), (clipped * mask).sum() / denominator,
                                (kl.detach() * mask).sum() / denominator))
    return loss, metrics
