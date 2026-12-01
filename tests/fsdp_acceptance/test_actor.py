"""Test-only actor and scoped observation of the real FSDP training loop."""

import importlib.metadata
import os
import sys
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.distributed as dist

from slime.backends.fsdp_utils.actor import FSDPTrainRayActor
from slime.utils import accelerator

# This module is a Ray actor adapter, not a pytest test module.
__test__ = False


@contextmanager
def observe_training(trainer, data, observer):
    """Observe actual forward/clip/step boundaries without copying train_batch.

    The wrappers return the original values and restore all methods on exit.
    The oracle's reference backward uses its own model and optimizer. Metrics
    are attached after train_batch returns, where its authoritative reports are
    available; no production hook or alternative training loop is required.
    """
    from slime.backends.fsdp_utils import trainer as trainer_module

    forward = trainer._forward
    clip = trainer_module.clip_sharded_gradients
    optimizer_step = trainer.optimizer.step
    old = ([torch.as_tensor(value).float().detach().cpu().clone() for value in data["rollout_log_probs"]]
           if trainer.args.use_rollout_logprobs else [None] * len(data["tokens"]))
    step = 0
    prepared = False
    checked_old = False

    def observed_forward(batch, indices):
        nonlocal prepared, checked_old
        if torch.is_grad_enabled():
            if not checked_old:
                observer.check_old(old)
                checked_old = True
            if not prepared:
                observer.prepare_step(step, trainer.model)
                prepared = True
        values = forward(batch, indices)
        if torch.is_grad_enabled():
            observer.check_log_probs(step, indices, values)
        else:
            for index, value in zip(indices, values, strict=True):
                old[index] = value.detach().cpu().clone()
        return values

    def observed_clip(model, max_norm):
        observer.check_gradients(step, model)
        return clip(model, max_norm)

    def observed_step(*args, **kwargs):
        nonlocal step, prepared
        result = optimizer_step(*args, **kwargs)
        observer.check_update(step, trainer.model, {})
        step += 1
        prepared = False
        return result

    with patch.object(trainer, "_forward", observed_forward), \
            patch.object(trainer_module, "clip_sharded_gradients", observed_clip), \
            patch.object(trainer.optimizer, "step", observed_step):
        yield


class AcceptanceFSDPActor(FSDPTrainRayActor):
    """Add numerical probes only to actors created by the acceptance runner."""

    def init(self, args, role, with_ref=False, with_opd_teacher=False):
        self.imports_before_provider = sorted(
            name for name in sys.modules
            if name.split(".")[0] in {"megatron", "megatron_adaptor", "transformer_engine", "sglang"}
        )
        result = super().init(args, role, with_ref, with_opd_teacher)
        from fsdp_turbo.fsdp_turbo import FSDPTurbo
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig

        self.provider = FSDPTurbo.__name__
        self.provider_config = FSDPTurboConfig.__name__
        self.grpo_observer = None
        return result

    def check_runtime(self):
        """Collectively check F32/BF16 collectives and worker import isolation."""
        device = torch.device(accelerator.device_type(), accelerator.current_device())
        checks = []
        expected_sum = self._world_size * (self._world_size + 1) // 2
        for dtype in (torch.float32, torch.bfloat16):
            local = torch.full((8,), self._rank + 1, device=device, dtype=dtype)
            reduced = local.clone()
            dist.all_reduce(reduced)
            torch.testing.assert_close(reduced, torch.full_like(reduced, expected_sum), rtol=0, atol=0)
            gathered = torch.empty(8 * self._world_size, device=device, dtype=dtype)
            dist.all_gather_into_tensor(gathered, local)
            expected = torch.arange(1, self._world_size + 1, device=device, dtype=dtype).repeat_interleave(8)
            torch.testing.assert_close(gathered, expected, rtol=0, atol=0)
            scattered = torch.empty_like(local)
            dist.reduce_scatter_tensor(scattered, local.repeat(self._world_size))
            torch.testing.assert_close(scattered, torch.full_like(scattered, expected_sum), rtol=0, atol=0)
            checks.append({"dtype": str(dtype), "all_reduce": True, "all_gather": True, "reduce_scatter": True})
        forbidden = sorted(name for name in sys.modules
                           if name.split(".")[0] in {"megatron", "megatron_adaptor", "sglang"})
        optional_provider_imports = sorted({name.split(".")[0] for name in sys.modules
                                            if name.startswith("transformer_engine")})
        return {"rank": self._rank, "world_size": self._world_size, "device": str(device),
                "pid": os.getpid(), "python": sys.executable,
                "transformers": importlib.metadata.version("transformers"),
                "provider": self.provider, "provider_config": self.provider_config,
                "train_parallel_config": self.train_parallel_config,
                "forbidden_imports": forbidden, "checks": checks,
                "imports_before_provider": self.imports_before_provider,
                "optional_provider_imports": optional_provider_imports}

    def check_model(self):
        from .model_check import check_model

        return check_model(self.args)

    def prepare_grpo_check(self, rollout_data_ref):
        from slime.utils.data import process_rollout_data
        from .grpo_check import GRPOOracle

        data = process_rollout_data(rollout_data_ref, self._rank, self._world_size)
        self.grpo_observer = GRPOOracle(self.args, data)
        return {"rank": self._rank, "reference_ready": True}

    def train(self, rollout_id, rollout_data_ref, external_data=None):
        if self.grpo_observer is None:
            return super().train(rollout_id, rollout_data_ref, external_data)
        if external_data is not None:
            raise ValueError("The fixed GRPO fixture has no critic or teacher data")
        from slime.backends.fsdp_utils.trainer import FSDPTrainer
        from slime.utils.data import process_rollout_data

        data = process_rollout_data(rollout_data_ref, self._rank, self._world_size)
        if self.trainer is None:
            self.trainer = FSDPTrainer(self.args)
        observer = self.grpo_observer
        try:
            with observe_training(self.trainer, data, observer):
                result = self.trainer.train_batch(rollout_id, data)
            observer.steps = [dict(step) for step in result["steps"]]
            result["validation"] = observer.report(self.trainer)
            return result
        finally:
            self.grpo_observer = None

    def checkpoint_probe(self):
        from .checkpoint_check import state_probe

        return state_probe(self.trainer, self.weight_version)

    def training_progress(self):
        trainer = self.trainer
        return {"rank": self._rank, "pid": os.getpid(), "weight_version": self.weight_version,
                "optimizer_steps": trainer.optimizer_steps if trainer else 0,
                "last_rollout_id": trainer.last_rollout_id if trainer else None}

    def shutdown(self):
        self.grpo_observer = None
        return super().shutdown()
