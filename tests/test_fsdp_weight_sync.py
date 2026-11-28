import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from slime.backends.fsdp_utils.publication import validate_acknowledgements
from slime.backends.fsdp_utils.weight_sync import write_snapshot


class Config:
    tie_word_embeddings = True

    def save_pretrained(self, path):
        (path / "config.json").write_text('{"model_type":"qwen3","tie_word_embeddings":true}')


class TiedModel(torch.nn.Module):
    config = Config()

    def __init__(self):
        super().__init__()
        self.input_embedding = torch.nn.Embedding(4, 3)
        self.output_head = torch.nn.Linear(3, 4, bias=False)
        self.output_head.weight = self.input_embedding.weight

    def get_input_embeddings(self):
        return self.input_embedding

    def get_output_embeddings(self):
        return self.output_head


def test_export_preserves_tied_hf_names_without_alias(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "tokenizer.json").write_text('{}')
    tensor = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    target = tmp_path / "weights/v1"
    state = {"input_embedding.weight": tensor, "output_head.weight": tensor}
    result = write_snapshot(TiedModel(), state, source, target, 1, 0)
    loaded = load_file(target / "model.safetensors")
    assert set(loaded) == set(state)
    assert torch.equal(loaded["input_embedding.weight"], loaded["output_head.weight"])
    assert loaded["output_head.weight"].dtype == torch.bfloat16
    assert json.loads((target / "fsdp-publication.json").read_text()) == result
    assert not result["resumable_training_checkpoint"]
    assert not list(target.parent.glob(".v1-*"))
    with pytest.raises(FileExistsError):
        write_snapshot(TiedModel(), state, source, target, 1, 0)
    assert load_file(target / "model.safetensors")["output_head.weight"].equal(tensor)


def test_failed_export_never_publishes_partial_directory(tmp_path):
    target = tmp_path / "v1"
    state = {"input_embedding.weight": torch.zeros(2), "output_head.weight": torch.ones(2)}
    with pytest.raises(ValueError, match="tied"):
        write_snapshot(TiedModel(), state, tmp_path, target, 1, 0)
    assert not target.exists()
    assert not list(tmp_path.glob(".v1-*"))


@pytest.mark.parametrize("replies,versions", [([], []), ([{"success": False}], ["1"]),
    ([{}], ["1"]), ([None], ["1"]), ([{"success": True}], ["0"]),
    ([{"success": True}], ["1", "1"])])
def test_reload_must_acknowledge_success_and_exact_version(replies, versions):
    with pytest.raises(RuntimeError):
        validate_acknowledgements(replies, versions, "1")


def test_reload_accepts_complete_acknowledgements():
    validate_acknowledgements([{"success": True}, {"success": True}], [1, "1"], "1")


@pytest.mark.parametrize("status", [200, 404, 401, 500])
def test_sglang_version_fallback_only_for_missing_endpoint(monkeypatch, status):
    import requests
    from slime.backends.sglang_utils.sglang_engine import SGLangEngine

    calls = []

    def get(url, timeout):
        calls.append((url, timeout))
        reply = requests.Response()
        reply.status_code = status if len(calls) == 1 else 200
        reply._content = b'{"weight_version":"7"}'
        return reply

    monkeypatch.setattr(requests, "get", get)
    engine = SimpleNamespace(node_rank=0, server_host="127.0.0.1", server_port=1234,
                             args=SimpleNamespace(rollout_health_check_timeout=5))
    if status in (401, 500):
        with pytest.raises(requests.HTTPError):
            SGLangEngine.get_weight_version(engine)
    else:
        assert SGLangEngine.get_weight_version(engine) == "7"
    assert len(calls) == (2 if status == 404 else 1)
    if status == 404:
        assert calls[-1] == ("http://127.0.0.1:1234/model_info", 5)


def test_online_parser_registers_serving_without_megatron(monkeypatch, tmp_path):
    import sys
    from slime.utils.arguments import parse_args

    (tmp_path / "config.json").write_text('{"model_type":"qwen3"}')
    monkeypatch.setattr(sys, "argv", ["train.py", "--train-backend", "fsdp", "--fsdp-online-check",
        "--fsdp-python-executable", sys.executable, "--fsdp-init-report", str(tmp_path / "report.json"),
        "--hf-checkpoint", str(tmp_path), "--actor-num-gpus-per-node", "2", "--num-gpus-per-node", "4",
        "--rollout-num-gpus", "2", "--rollout-num-gpus-per-engine", "2", "--num-rollout", "2", "--rollout-batch-size", "2",
        "--prompt-data", str(tmp_path / "qa.jsonl"), "--update-weight-transport", "disk",
        "--update-weight-disk-dir", str(tmp_path / "weights"), "--update-weight-disk-keep-files",
        "--sglang-device", "npu", "--sglang-attention-backend", "ascend"])
    before = set(sys.modules)
    args = parse_args()
    assert args.fsdp_online_check and not args.debug_train_only
    assert args.bf16 and not args.fp16 and args.sglang_tp_size == 2
    assert args.sglang_device == "npu" and args.sglang_attention_backend == "ascend"
    assert not any(name.split('.')[0] in {"megatron", "megatron_adaptor"} for name in set(sys.modules) - before)
