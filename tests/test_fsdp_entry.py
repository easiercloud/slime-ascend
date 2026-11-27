"""Regression checks for the FSDP entry, run without optional trainer imports."""

import importlib.abc
import sys

import pytest

from slime.utils.arguments import parse_args


class BlockTrainingDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"megatron", "megatron_adaptor", "transformer_engine", "sglang"}:
            raise AssertionError(f"Unexpected optional dependency: {fullname}")


@pytest.fixture
def cli(monkeypatch, tmp_path):
    argv = ["train.py", "--train-backend", "fsdp", "--fsdp-provider", "fsdpturbo",
            "--fsdp-init-only", "--fsdp-python-executable", sys.executable,
            "--fsdp-init-report", str(tmp_path / "report.json"),
            "--actor-num-gpus-per-node", "2", "--num-gpus-per-node", "4", "--rollout-batch-size", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    blocker = BlockTrainingDependencies()
    sys.meta_path.insert(0, blocker)
    yield argv
    sys.meta_path.remove(blocker)


def test_fsdp_parser_owns_defaults_without_megatron(cli):
    args, restore = parse_args(return_restore_plan=True)
    assert args.train_backend == "fsdp"
    assert args.actor_num_gpus_per_node == 2
    assert args.start_rollout_id == 0
    assert args.offload_train is False
    assert args.debug_train_only is True
    assert restore.mode == "new"


@pytest.mark.parametrize("option", ["--colocate", "--offload-train", "--use-kl-loss", "--release-train"])
def test_reject_unsupported_modes(cli, option):
    cli.append(option)
    with pytest.raises(ValueError, match="not supported"):
        parse_args()


def test_reject_training_until_implemented(cli):
    cli.remove("--fsdp-init-only")
    with pytest.raises(ValueError, match="not implemented"):
        parse_args()


def test_reject_unknown_argument(cli):
    cli.append("--fsdp-typo")
    with pytest.raises(SystemExit):
        parse_args()


def test_fsdp_actor_import_is_lazy(cli):
    from slime.backends.fsdp_utils.actor import FSDPTrainRayActor
    assert FSDPTrainRayActor.__name__ == "FSDPTrainRayActor"


def test_model_check_requires_local_checkpoint(cli):
    cli[cli.index("--fsdp-init-only")] = "--fsdp-model-check"
    with pytest.raises(ValueError, match="local --hf-checkpoint"):
        parse_args()


def test_model_check_modes_are_exclusive(cli):
    cli.append("--fsdp-model-check")
    with pytest.raises(SystemExit):
        parse_args()


def test_model_check_parser_stays_lazy(cli, tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "qwen3"}')
    cli[cli.index("--fsdp-init-only")] = "--fsdp-model-check"
    cli.extend(["--hf-checkpoint", str(tmp_path)])
    args = parse_args()
    assert args.fsdp_model_check and not args.fsdp_init_only


@pytest.mark.parametrize("extra", [[], ["--entropy-coef", "0.1"], ["--normalize-advantages"],
                                   ["--rollout-temperature", "0"], ["--use-dynamic-batch-size"]])
def test_grpo_check_parser_and_rejections(cli, tmp_path, extra):
    (tmp_path / "config.json").write_text('{"model_type": "qwen3"}')
    cli[cli.index("--fsdp-init-only")] = "--fsdp-grpo-check"
    cli.extend(["--hf-checkpoint", str(tmp_path), *extra])
    if extra:
        with pytest.raises(ValueError):
            parse_args()
    else:
        assert parse_args().fsdp_grpo_check
