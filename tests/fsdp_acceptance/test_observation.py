"""CPU checks of observation boundaries, without alternative training math."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from fsdp_acceptance.test_actor import observe_training
from slime.backends.fsdp_utils import trainer as trainer_module


def test_observation_wraps_original_methods_and_restores_them():
    forward = Mock(return_value=[torch.tensor([1.0])])
    step = Mock(return_value="original step result")
    clip = Mock(return_value=2.0)
    trainer = SimpleNamespace(_forward=forward, optimizer=SimpleNamespace(step=step),
                              args=SimpleNamespace(use_rollout_logprobs=False), model=object())
    observer = Mock()
    data = {"tokens": [[1]]}
    with patch.object(trainer_module, "clip_sharded_gradients", clip):
        with observe_training(trainer, data, observer):
            with torch.no_grad():
                trainer._forward(data, [0])
            for _ in range(2):
                trainer._forward(data, [0])
                assert trainer_module.clip_sharded_gradients(trainer.model, 1.0) == 2.0
                assert trainer.optimizer.step() == "original step result"
        assert trainer._forward is forward
        assert trainer.optimizer.step is step
        assert trainer_module.clip_sharded_gradients is clip
    assert forward.call_count == 3
    assert observer.check_old.call_count == 1
    assert torch.equal(observer.check_old.call_args.args[0][0], torch.tensor([1.0]))
    assert [call.args[0] for call in observer.prepare_step.call_args_list] == [0, 1]
    assert [call.args[0] for call in observer.check_gradients.call_args_list] == [0, 1]
    assert [call.args[0] for call in observer.check_update.call_args_list] == [0, 1]
    assert step.call_count == clip.call_count == 2


def test_observation_restores_methods_when_reference_fails():
    forward = Mock()
    step = Mock()
    trainer = SimpleNamespace(_forward=forward, optimizer=SimpleNamespace(step=step),
                              args=SimpleNamespace(use_rollout_logprobs=True), model=object())
    observer = Mock()
    observer.prepare_step.side_effect = RuntimeError("reference failed")
    original_clip = trainer_module.clip_sharded_gradients
    with pytest.raises(RuntimeError, match="reference failed"):
        with observe_training(trainer, {"tokens": [[1]], "rollout_log_probs": [[0.0]]}, observer):
            trainer._forward({}, [0])
    assert trainer._forward is forward
    assert trainer.optimizer.step is step
    assert trainer_module.clip_sharded_gradients is original_clip
    forward.assert_not_called()
    step.assert_not_called()
