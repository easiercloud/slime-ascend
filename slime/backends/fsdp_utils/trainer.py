"""FSDPTurbo GRPO updates consuming Slime's existing rollout batch contract."""

import math

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule

from slime.utils import accelerator
from slime.utils.distributed_utils import get_gloo_group

from .grpo import collate, microbatch_loss, response_log_probs, validate_batch
from .model import load_model, wrap_model


def collective_validate(data, args, vocab_size):
    """Reject a bad rank's input on every rank before any model collectives."""
    error = None
    try:
        validate_batch(data, vocab_size)
        if args.use_rollout_logprobs and "rollout_log_probs" not in data:
            raise ValueError("--use-rollout-logprobs requires rollout_log_probs")
    except (ValueError, TypeError, IndexError, KeyError, RuntimeError) as exc:
        error = str(exc)
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error, group=get_gloo_group())
    if any(errors):
        raise ValueError(f"Invalid distributed GRPO batch: {errors}")
    plan = {key: data[key] for key in ("partition", "num_microbatches", "global_batch_sizes",
                                      "micro_batch_indices", "rollout_ids", "rollout_mask_sums", "rewards")}
    plan["mask_sums"] = [int(torch.as_tensor(mask).sum()) for mask in data["loss_masks"]]
    plans = [None] * dist.get_world_size()
    dist.all_gather_object(plans, plan, group=get_gloo_group())
    for other in plans:
        if any(other[key] != plan[key] for key in ("num_microbatches", "global_batch_sizes")):
            raise ValueError("Training ranks disagree on optimizer-step schedule")
    partitions = [i for p in plans for i in p["partition"]]
    if len(set(partitions)) != len(partitions):
        raise ValueError("Training ranks received overlapping sample partitions")
    offset = 0
    seen_rollouts = set()
    for count, global_size in zip(plan["num_microbatches"], plan["global_batch_sizes"], strict=True):
        totals, reported, rewards = {}, {}, {}
        for p in plans:
            for mb in p["micro_batch_indices"][offset:offset + count]:
                for i in mb:
                    rid = p["rollout_ids"][i]
                    totals[rid] = totals.get(rid, 0) + p["mask_sums"][i]
                    denominator = float(p["rollout_mask_sums"][i])
                    if rid in reported and reported[rid] != denominator:
                        raise ValueError("Segments disagree on whole-rollout mask totals")
                    reported[rid] = denominator
                    reward = float(p["rewards"][i])
                    if rid in rewards and rewards[rid] != reward:
                        raise ValueError("Segments disagree on normalized rollout reward")
                    rewards[rid] = reward
        if totals != reported or len(totals) != global_size or seen_rollouts.intersection(totals):
            raise ValueError("Invalid global rollout counts, mask totals or cross-step segmentation")
        seen_rollouts.update(totals)
        offset += count


def make_optimizer(parameters, args):
    return torch.optim.AdamW(parameters, lr=args.lr,
                             betas=(args.fsdp_adam_beta1, args.fsdp_adam_beta2),
                             eps=args.fsdp_adam_eps, weight_decay=args.fsdp_weight_decay, foreach=False)


def clip_sharded_gradients(model, max_norm):
    norm2 = torch.zeros((), device=accelerator.device())
    for parameter in model.parameters():
        if parameter.grad is None:
            raise ValueError("GRPO backward left a parameter without a gradient")
        norm2 += parameter.grad.to_local().float().square().sum()
    # This backend fixes replica-DP=1; every unique shard contributes once.
    dist.all_reduce(norm2)
    norm = norm2.sqrt().item()
    if not math.isfinite(norm):
        raise ValueError("Nonfinite GRPO gradient norm; optimizer step cancelled")
    scale = min(1.0, max_norm / (norm + 1e-6)) if max_norm > 0 else 1.0
    for parameter in model.parameters():
        parameter.grad.mul_(scale)
    return norm


class GRPOTrainer:
    def __init__(self, args):
        from fsdp_turbo.utils.device import set_accelerator_compatible

        set_accelerator_compatible()
        self.args = args
        self.model = load_model(args.hf_checkpoint, torch.float32)
        self.turbo = wrap_model(self.model, dist.get_world_size())
        self.optimizer = make_optimizer(self.model.parameters(), args)
        self.optimizer_steps = 0
        self.last_rollout_id = None

    def _forward(self, data, indices):
        batch = collate(data, indices, accelerator.device())
        logits = self.turbo(**batch).logits
        return response_log_probs(logits, batch["input_ids"], [data["total_lengths"][i] for i in indices],
                                  [data["response_lengths"][i] for i in indices], self.args.rollout_temperature)

    def train_batch(self, rollout_id, data, observer=None):
        args, world = self.args, dist.get_world_size()
        collective_validate(data, args, self.model.config.vocab_size)
        self.turbo.train()
        # Freeze old-policy logprobs for the ENTIRE rollout before any updates.
        if args.use_rollout_logprobs:
            old = [torch.as_tensor(value).float().detach().clone() for value in data["rollout_log_probs"]]
        else:
            old = [None] * len(data["tokens"])
            with torch.no_grad():
                for indices in data["micro_batch_indices"]:
                    for i, value in zip(indices, self._forward(data, indices), strict=True):
                        old[i] = value.detach().cpu().clone()
        # A no-grad forward can leave root parameters gathered. Return to FP32
        # shards before inspecting master weights or starting the training pass.
        for module in self.model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        if observer is not None:
            observer.check_old(old)
        offset = 0
        reports = []
        for step, (count, global_size) in enumerate(zip(data["num_microbatches"], data["global_batch_sizes"], strict=True)):
            if observer is not None:
                observer.prepare_step(step, self.model)
            self.optimizer.zero_grad(set_to_none=True)
            metrics = torch.zeros(3, device=accelerator.device())
            for indices in data["micro_batch_indices"][offset:offset + count]:
                log_probs = self._forward(data, indices)
                loss, micro_metrics = microbatch_loss(args, data, indices, log_probs, old)
                # FSDP averages across ranks, but accumulates microbatches by sum.
                # Do not divide again by the number of microbatches.
                (loss * (world / global_size)).backward()
                metrics += micro_metrics
                if observer is not None:
                    observer.check_log_probs(step, indices, log_probs)
            dist.all_reduce(metrics)
            metrics /= global_size
            if not torch.isfinite(metrics).all():
                raise ValueError("Nonfinite GRPO metrics; optimizer step cancelled")
            if observer is not None:
                observer.check_gradients(step, self.model)
            grad_norm = clip_sharded_gradients(self.model, args.clip_grad)
            self.optimizer.step()
            self.optimizer_steps += 1
            report = {"step": self.optimizer_steps, "loss": metrics[0].item(),
                      "pg_clipfrac": metrics[1].item(), "ppo_kl": metrics[2].item(),
                      "grad_norm": grad_norm, "lr": args.lr, "global_rollouts": global_size,
                      "microbatches_per_rank": count}
            if observer is not None:
                observer.check_update(step, self.model, report)
            reports.append(report)
            offset += count
        self.optimizer.zero_grad(set_to_none=True)
        self.last_rollout_id = rollout_id
        return {"rollout_id": rollout_id, "optimizer_steps": self.optimizer_steps, "steps": reports,
                "partition": data["partition"],
                "old_log_probs_source": "rollout" if args.use_rollout_logprobs else "frozen_actor"}
