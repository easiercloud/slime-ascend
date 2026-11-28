"""Regression checks for the FSDP entry, run without optional trainer imports."""

import importlib.abc
import sys
from types import ModuleType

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


@pytest.mark.parametrize(
    "random_init,estimator,train_devices,rollout_devices,devices_per_engine",
    [
        (False, "gspo", 4, 2, 2),
        (True, "cispo", 6, 4, 2),
    ],
)
def test_sync_model_sources_and_topology(
    monkeypatch, tmp_path, random_init, estimator, train_devices, rollout_devices, devices_per_engine
):
    # Exercise the driver's CLI wiring without importing the NPU serving runtime.
    serving = ModuleType("slime.backends.sglang_utils.arguments")

    def serving_args(parser):
        parser.set_defaults(sglang_dp_size=1, sglang_pp_size=1, sglang_load_format="auto")
        return parser

    def validate_serving(args):
        args.sglang_tp_size = args.rollout_num_gpus_per_engine

    serving.add_sglang_arguments = serving_args
    serving.validate_args = validate_serving
    monkeypatch.setitem(sys.modules, serving.__name__, serving)
    assets = tmp_path / "hf"
    assets.mkdir()
    config = assets / "config.json"
    config.write_text('{"model_type": "llama"}')
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt": "hello"}\n')
    argv = [
        "train.py", "--train-backend", "fsdp", "--fsdp-sync-train",
        "--actor-num-gpus-per-node", str(train_devices), "--num-gpus-per-node", str(train_devices + rollout_devices),
        "--rollout-num-gpus", str(rollout_devices), "--rollout-num-gpus-per-engine", str(devices_per_engine),
        "--rollout-batch-size", str(train_devices), "--global-batch-size", str(train_devices * 2),
        "--save", str(tmp_path / "training"), "--save-interval", "1", "--num-rollout", "1",
        "--prompt-data", str(prompts), "--update-weight-transport", "disk",
        "--rollout-top-k", "-1", "--rollout-top-p", "1",
        "--update-weight-disk-dir", str(tmp_path / "weights"), "--update-weight-disk-keep-files",
        "--flush-cache-interval", "1", "--advantage-estimator", estimator,
    ]
    argv += ["--fsdp-random-init", "--fsdp-model-config", str(config)] if random_init else ["--hf-checkpoint", str(assets)]
    if estimator == "cispo":
        argv.extend(["--eps-clip", "1.0", "--eps-clip-high", "0.2"])
    monkeypatch.setattr(sys, "argv", argv)
    args, _ = parse_args(return_restore_plan=True)

    assert args.fsdp_random_init == random_init
    assert args.hf_checkpoint == str(assets)
    assert args.sglang_load_format == ("dummy" if random_init else "auto")
    assert args.advantage_estimator == estimator
    assert args.actor_num_gpus_per_node == train_devices
    assert args.rollout_num_gpus == rollout_devices
    assert args.sglang_tp_size == devices_per_engine
