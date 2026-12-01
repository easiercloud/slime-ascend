"""Production FSDP entry stays independent from the acceptance runner."""

import ast
import importlib.abc
import sys
from pathlib import Path
from types import ModuleType

import pytest

from slime.utils.arguments import parse_args


class BlockTrainingDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "megatron", "megatron_adaptor", "transformer_engine", "sglang", "fsdp_acceptance", "tests"
        }:
            raise AssertionError(f"Unexpected optional dependency: {fullname}")


def make_sync_cli(monkeypatch, tmp_path, *, random_init=False, estimator="grpo", train_devices=2,
                  rollout_devices=2, devices_per_engine=2, model=None, prompt=None, save=None, weights=None):
    """Use the real driver parser while isolating the optional serving library."""
    serving = ModuleType("slime.backends.sglang_utils.arguments")

    def serving_args(parser):
        parser.add_argument("--sglang-device")
        parser.add_argument("--sglang-attention-backend")
        parser.set_defaults(sglang_dp_size=1, sglang_pp_size=1, sglang_load_format="auto")
        return parser

    def validate_serving(args):
        args.sglang_tp_size = args.rollout_num_gpus_per_engine

    serving.add_sglang_arguments = serving_args
    serving.validate_args = validate_serving
    monkeypatch.setitem(sys.modules, serving.__name__, serving)
    assets = Path(model) if model else tmp_path / "hf"
    assets.mkdir(exist_ok=True)
    config = assets / "config.json"
    if not config.exists():
        config.write_text('{"model_type":"llama"}')
    prompts = Path(prompt) if prompt else tmp_path / "prompts.jsonl"
    if not prompts.exists():
        prompts.write_text('{"prompt":"hello"}\n')
    argv = [
        "train.py", "--train-backend", "fsdp", "--fsdp-sync-train",
        "--fsdp-python-executable", sys.executable,
        "--actor-num-gpus-per-node", str(train_devices), "--num-gpus-per-node", str(train_devices + rollout_devices),
        "--rollout-num-gpus", str(rollout_devices), "--rollout-num-gpus-per-engine", str(devices_per_engine),
        "--rollout-batch-size", str(train_devices), "--global-batch-size", str(train_devices * 2),
        "--save", str(save or tmp_path / "training"), "--save-interval", "1", "--num-rollout", "1",
        "--prompt-data", str(prompts), "--update-weight-transport", "disk",
        "--rollout-top-k", "-1", "--rollout-top-p", "1",
        "--update-weight-disk-dir", str(weights or tmp_path / "weights"), "--update-weight-disk-keep-files",
        "--flush-cache-interval", "1", "--advantage-estimator", estimator,
    ]
    argv += ["--fsdp-random-init", "--fsdp-model-config", str(config)] if random_init else ["--hf-checkpoint", str(assets)]
    if estimator == "cispo":
        argv.extend(["--eps-clip", "1.0", "--eps-clip-high", "0.2"])
    monkeypatch.setattr(sys, "argv", argv)
    return argv


@pytest.fixture
def cli(monkeypatch, tmp_path):
    argv = make_sync_cli(monkeypatch, tmp_path)
    blocker = BlockTrainingDependencies()
    sys.meta_path.insert(0, blocker)
    yield argv
    sys.meta_path.remove(blocker)


def test_fsdp_parser_owns_training_defaults_without_megatron_or_acceptance(cli):
    args, restore = parse_args(return_restore_plan=True)
    assert args.train_backend == "fsdp" and args.fsdp_sync_train
    assert args.actor_num_gpus_per_node == 2
    assert args.start_rollout_id == 0
    assert args.offload_train is False and args.debug_train_only is False
    assert restore.mode == "new"
    assert not any(hasattr(args, name) for name in (
        "fsdp_init_only", "fsdp_model_check", "fsdp_grpo_check", "fsdp_online_check",
        "fsdp_checkpoint_check", "fsdp_init_report",
    ))


@pytest.mark.parametrize("option", ["--colocate", "--offload-train", "--use-kl-loss", "--release-train"])
def test_reject_unsupported_modes(cli, option):
    cli.append(option)
    with pytest.raises(ValueError, match="not supported"):
        parse_args()


def test_sync_training_mode_is_explicit(cli):
    cli.remove("--fsdp-sync-train")
    with pytest.raises(ValueError, match="fsdp-sync-train"):
        parse_args()


@pytest.mark.parametrize("removed", [
    ["--fsdp-init-only"], ["--fsdp-model-check"], ["--fsdp-grpo-check"], ["--fsdp-online-check"],
    ["--fsdp-checkpoint-check"], ["--fsdp-init-report", "report.json"],
    ["--fsdp-checkpoint-save", "checkpoint"], ["--fsdp-checkpoint-load", "checkpoint"],
])
def test_production_parser_rejects_removed_acceptance_arguments(cli, removed, capsys):
    cli.extend(removed)
    with pytest.raises(SystemExit):
        parse_args()
    assert removed[0] in capsys.readouterr().err


def test_reject_unknown_argument(cli):
    cli.append("--fsdp-typo")
    with pytest.raises(SystemExit):
        parse_args()


def test_fsdp_actor_import_is_lazy(cli):
    from slime.backends.fsdp_utils.actor import FSDPTrainRayActor
    assert FSDPTrainRayActor.__name__ == "FSDPTrainRayActor"


def test_training_requires_local_model_source(cli):
    index = cli.index("--hf-checkpoint")
    del cli[index:index + 2]
    with pytest.raises(ValueError, match="local --hf-checkpoint"):
        parse_args()


@pytest.mark.parametrize("extra", [["--entropy-coef", "0.1"], ["--normalize-advantages"],
                                   ["--rollout-temperature", "0"], ["--use-dynamic-batch-size"]])
def test_policy_rejections_apply_to_real_training(cli, extra):
    cli.extend(extra)
    with pytest.raises(ValueError):
        parse_args()


@pytest.mark.parametrize(
    "random_init,estimator,train_devices,rollout_devices,devices_per_engine",
    [(False, "gspo", 4, 2, 2), (True, "cispo", 6, 4, 2)],
)
def test_sync_model_sources_and_topology(
    monkeypatch, tmp_path, random_init, estimator, train_devices, rollout_devices, devices_per_engine
):
    make_sync_cli(monkeypatch, tmp_path, random_init=random_init, estimator=estimator,
                  train_devices=train_devices, rollout_devices=rollout_devices, devices_per_engine=devices_per_engine)
    args, _ = parse_args(return_restore_plan=True)
    assert args.fsdp_random_init == random_init
    assert args.hf_checkpoint == str(tmp_path / "hf")
    assert args.sglang_load_format == ("dummy" if random_init else "auto")
    assert args.advantage_estimator == estimator
    assert args.actor_num_gpus_per_node == train_devices
    assert args.rollout_num_gpus == rollout_devices and args.sglang_tp_size == devices_per_engine


def test_production_backend_and_driver_do_not_import_acceptance_code():
    root = Path(__file__).resolve().parents[1]
    backend = root / "slime/backends/fsdp_utils"
    removed = {"grpo_fixture", "checkpoint_check", "grpo_check", "model_check", "online_check", "preflight", "audit"}
    assert not any((backend / (name + ".py")).exists() for name in removed)
    for path in [*backend.glob("*.py"), root / "train.py"]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.startswith(("tests.", "fsdp_acceptance")), path
                if node.level or module.startswith("slime.backends.fsdp_utils."):
                    assert module.rsplit(".", 1)[-1] not in removed, path
            elif isinstance(node, ast.Import):
                assert all(not item.name.startswith(("tests.", "fsdp_acceptance")) for item in node.names), path


def make_acceptance_cli(monkeypatch, tmp_path, mode):
    """Give fixed checks their own entry point, without production save state."""
    argv = make_sync_cli(monkeypatch, tmp_path)
    argv.remove("--fsdp-sync-train")
    for flag in ("--save", "--save-interval"):
        position = argv.index(flag)
        del argv[position:position + 2]
    argv.extend(["--check", mode, "--report", str(tmp_path / "report.json"), "--micro-batch-size", "2"])
    if mode == "online":
        argv[argv.index("--num-rollout") + 1] = "2"
    if mode == "checkpoint":
        argv.extend(["--checkpoint-save", str(tmp_path / "checkpoints")])
    return argv


@pytest.mark.parametrize("mode", ["init", "model", "grpo", "checkpoint", "online"])
def test_checks_have_a_separate_acceptance_parser(monkeypatch, tmp_path, mode):
    from fsdp_acceptance.run import parse_acceptance_args

    argv = make_acceptance_cli(monkeypatch, tmp_path, mode)
    args, restore = parse_acceptance_args(argv[1:])
    assert args.check == mode and args.report == tmp_path / "report.json"
    assert args.debug_train_only == (mode != "online")
    assert args.fsdp_sync_train == (mode == "online")
    assert restore.mode == "new"
    if mode == "checkpoint":
        assert args.fsdp_checkpoint_save == tmp_path / "checkpoints"
        assert args.fsdp_checkpoint_load is None


@pytest.mark.parametrize("mode", ["grpo", "checkpoint"])
@pytest.mark.parametrize("extra,reason", [
    (["--global-batch-size", "8"], "batch sizes"),
    (["--use-rollout-logprobs"], "recomputes actor logprobs"),
    (["--advantage-estimator", "gspo"], "require --advantage-estimator grpo"),
    (["--fsdp-optimizer-type", "Adam"], "default AdamW"),
])
def test_fixed_oracle_limits_stay_in_acceptance_parser(monkeypatch, tmp_path, mode, extra, reason):
    from fsdp_acceptance.run import parse_acceptance_args

    argv = make_acceptance_cli(monkeypatch, tmp_path, mode)
    with pytest.raises(ValueError, match=reason):
        parse_acceptance_args(argv[1:] + extra)


def test_acceptance_report_is_required(monkeypatch, tmp_path):
    from fsdp_acceptance.run import parse_acceptance_args

    argv = make_acceptance_cli(monkeypatch, tmp_path, "init")
    position = argv.index("--report")
    del argv[position:position + 2]
    with pytest.raises(SystemExit):
        parse_acceptance_args(argv[1:])
