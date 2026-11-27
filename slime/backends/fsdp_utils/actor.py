"""FSDP actor lifecycle and opt-in model validation."""

import importlib.metadata
import os
import sys

import torch
import torch.distributed as dist

from slime.ray.train_actor import TrainRayActor
from slime.utils import accelerator
from slime.utils.distributed_utils import set_gloo_group


class FSDPTrainRayActor(TrainRayActor):
    """Own one training rank and its communication groups."""

    def init(self, args, role, with_ref=False, with_opd_teacher=False):
        from slime.backends.fsdp_utils.arguments import validate_fsdp_args

        validate_fsdp_args(args)
        if role != "actor" or with_ref or with_opd_teacher:
            raise ValueError("FSDP currently supports only an actor without reference or teacher models")
        # Establish rendezvous before provider imports can trigger slow JIT builds.
        super().init(args, role, with_ref, with_opd_teacher)
        self.imports_before_provider = sorted(
            name for name in sys.modules
            if name.split(".")[0] in {"megatron", "megatron_adaptor", "transformer_engine", "sglang"}
        )
        from fsdp_turbo.fsdp_turbo import FSDPTurbo
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig

        self.provider = FSDPTurbo.__name__
        self.provider_config = FSDPTurboConfig.__name__
        self.grpo_trainer = None
        self.grpo_observer = None
        self.weight_version = getattr(args, "update_weight_start_version", 0)
        self.train_parallel_config = {
            "dp_size": self._world_size, "cp_size": 1, "vpp_size": 1,
            "microbatch_group_size_per_vp_stage": 1,
        }
        if getattr(args, "fsdp_checkpoint_load", None):
            from .checkpoint import load
            from .trainer import GRPOTrainer

            self.grpo_trainer = GRPOTrainer(args)
            metadata = load(self.grpo_trainer, args.fsdp_checkpoint_load)
            self.weight_version = max(self.weight_version, metadata["weight_version"])
            return metadata["next_rollout_id"]
        return args.start_rollout_id

    def check_runtime(self):
        """Collectively check both floating point formats and report isolation."""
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
        # FSDPTurbo registers optional CUDA ops even on NPU. Its upstream
        # imports can load TransformerEngine; distinguish these from Slime's
        # trainer dependencies instead of hiding modules or patching upstream.
        optional_provider_imports = sorted({name.split(".")[0] for name in sys.modules
                                            if name.startswith("transformer_engine")})
        return {
            "rank": self._rank, "world_size": self._world_size, "device": str(device),
            "pid": os.getpid(), "python": sys.executable,
            "transformers": importlib.metadata.version("transformers"),
            "provider": self.provider, "provider_config": self.provider_config,
            "train_parallel_config": self.train_parallel_config,
            "forbidden_imports": forbidden, "checks": checks,
            "imports_before_provider": self.imports_before_provider,
            "optional_provider_imports": optional_provider_imports,
        }

    def check_model(self):
        from slime.backends.fsdp_utils.model_check import check_model

        return check_model(self.args)

    def shutdown(self):
        """Destroy this actor's process groups before Ray releases its resources."""
        self.grpo_trainer = self.grpo_observer = None
        if dist.is_initialized():
            dist.destroy_process_group()
        set_gloo_group(None)
        return {"rank": self._rank, "distributed_initialized": dist.is_initialized()}

    def train(self, rollout_id, rollout_data_ref, external_data=None):
        from slime.backends.fsdp_utils.trainer import GRPOTrainer
        from slime.utils.data import process_rollout_data

        if not (self.args.fsdp_grpo_check or self.args.fsdp_online_check or getattr(self.args, "fsdp_checkpoint_check", False) or getattr(self.args, "fsdp_sync_train", False)) or external_data is not None:
            raise ValueError("FSDP train currently supports the fixed GRPO check without external data")
        data = process_rollout_data(rollout_data_ref, self._rank, self._world_size)
        if self.grpo_trainer is None:
            self.grpo_trainer = GRPOTrainer(self.args)
        result = self.grpo_trainer.train_batch(rollout_id, data, self.grpo_observer)
        if self.grpo_observer is not None:
            result["validation"] = self.grpo_observer.report(self.grpo_trainer)
            self.grpo_observer = None
        return result

    def prepare_grpo_check(self, rollout_data_ref):
        from slime.backends.fsdp_utils.grpo_check import GRPOOracle
        from slime.utils.data import process_rollout_data

        data = process_rollout_data(rollout_data_ref, self._rank, self._world_size)
        self.grpo_observer = GRPOOracle(self.args, data)
        return {"rank": self._rank, "reference_ready": True}

    def save_model(self, rollout_id, force_sync=False):
        from .checkpoint import save

        if not getattr(self.args, "fsdp_checkpoint_save", None) or self.grpo_trainer is None:
            raise ValueError("FSDP save requires --fsdp-checkpoint-save and an initialized trainer")
        # Writes are always synchronous; force_sync needs no separate behavior.
        return save(self.grpo_trainer, self.args.fsdp_checkpoint_save, rollout_id, self.weight_version)

    def checkpoint_probe(self):
        from .checkpoint_check import state_probe

        if not getattr(self.args, "fsdp_checkpoint_check", False):
            raise ValueError("State probe requires --fsdp-checkpoint-check")
        return state_probe(self.grpo_trainer, self.weight_version)

    def update_weights(self):
        from slime.backends.fsdp_utils.trainer import GRPOTrainer
        from slime.backends.fsdp_utils.weight_sync import export_weights

        if not (self.args.fsdp_online_check or getattr(self.args, "fsdp_sync_train", False)):
            raise ValueError("Weight publication requires --fsdp-online-check")
        if self.grpo_trainer is None:
            self.grpo_trainer = GRPOTrainer(self.args)
        report = export_weights(self.grpo_trainer, self.weight_version + 1)
        self.weight_version += 1
        return report

    def training_progress(self):
        trainer = self.grpo_trainer
        return {"rank": self._rank, "pid": os.getpid(), "weight_version": self.weight_version,
                "optimizer_steps": trainer.optimizer_steps if trainer else 0,
                "last_rollout_id": trainer.last_rollout_id if trainer else None}

    def sleep(self, tags=None):
        raise NotImplementedError("FSDP offload is not supported")

    def wake_up(self, tags=None):
        raise NotImplementedError("FSDP offload is not supported")
