"""FSDP training actor lifecycle, checkpointing and weight publication."""


import torch
import torch.distributed as dist

from slime.ray.train_actor import TrainRayActor
from slime.utils import accelerator
from slime.utils.distributed_utils import set_gloo_group


class FSDPTrainRayActor(TrainRayActor):
    """Own one training rank and its communication groups."""

    def init(self, args, role, with_ref=False, with_opd_teacher=False):
        if role != "actor" or with_ref or with_opd_teacher:
            raise ValueError("FSDP currently supports only an actor without reference or teacher models")
        # Establish rendezvous before provider imports can trigger slow JIT builds.
        super().init(args, role, with_ref, with_opd_teacher)
        self.trainer = None
        self.weight_version = getattr(args, "update_weight_start_version", 0)
        self.train_parallel_config = {
            "dp_size": self._world_size, "cp_size": 1, "vpp_size": 1,
            "microbatch_group_size_per_vp_stage": 1,
        }
        if getattr(args, "fsdp_checkpoint_load", None):
            from .checkpoint import load
            from .trainer import FSDPTrainer

            self.trainer = FSDPTrainer(args)
            metadata = load(self.trainer, args.fsdp_checkpoint_load)
            self.weight_version = max(self.weight_version, metadata["weight_version"])
            return metadata["next_rollout_id"]
        return args.start_rollout_id

    def shutdown(self):
        """Destroy this actor's process groups before Ray releases its resources."""
        self.trainer = None
        if dist.is_initialized():
            dist.destroy_process_group()
        set_gloo_group(None)
        return {"rank": self._rank, "distributed_initialized": dist.is_initialized()}

    def train(self, rollout_id, rollout_data_ref, external_data=None):
        from slime.backends.fsdp_utils.trainer import FSDPTrainer
        from slime.utils.data import process_rollout_data

        if external_data is not None:
            raise ValueError("FSDP training does not support critic or teacher data")
        data = process_rollout_data(rollout_data_ref, self._rank, self._world_size)
        if self.trainer is None:
            self.trainer = FSDPTrainer(self.args)
        return self.trainer.train_batch(rollout_id, data)

    def save_model(self, rollout_id, force_sync=False):
        from .checkpoint import save

        if not getattr(self.args, "fsdp_checkpoint_save", None) or self.trainer is None:
            raise ValueError("FSDP save requires --save and an initialized trainer")
        # Writes are always synchronous; force_sync needs no separate behavior.
        return save(self.trainer, self.args.fsdp_checkpoint_save, rollout_id, self.weight_version)

    def update_weights(self):
        from slime.backends.fsdp_utils.trainer import FSDPTrainer
        from slime.backends.fsdp_utils.weight_sync import export_weights

        if self.trainer is None:
            self.trainer = FSDPTrainer(self.args)
        report = export_weights(self.trainer, self.weight_version + 1)
        self.weight_version += 1
        return report

    def sleep(self, tags=None):
        raise NotImplementedError("FSDP offload is not supported")

    def wake_up(self, tags=None):
        raise NotImplementedError("FSDP offload is not supported")
