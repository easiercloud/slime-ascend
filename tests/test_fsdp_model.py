"""Test local HF construction, FSDP wrap selection and fixed-oracle masking."""

from fnmatch import fnmatchcase
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import GPT2Config

from slime.backends.fsdp_utils.model import _wrap_units, load_model, tied_embeddings
from slime.backends.fsdp_utils.model_check import causal_loss_sum, globally_normalized_loss


def test_variable_length_gradients_match_global_token_mean():
    torch.manual_seed(9)
    logits = torch.randn(2, 5, 11, requires_grad=True)
    tokens = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    loss0, count0 = causal_loss_sum(logits[:1], tokens[:1], mask[:1])
    loss1, count1 = causal_loss_sum(logits[1:], tokens[1:], mask[1:])
    assert (count0.item(), count1.item()) == (2, 4)
    distributed_mean = (globally_normalized_loss(loss0, 6, 2) + globally_normalized_loss(loss1, 6, 2)) / 2
    expected = F.cross_entropy(torch.cat((logits[0, :2], logits[1, :4])), torch.tensor([2, 3, 5, 6, 7, 8]))
    torch.testing.assert_close(distributed_mean, expected)
    actual_grad = torch.autograd.grad(distributed_mean, logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert torch.count_nonzero(actual_grad[0, 2:]) == 0


def test_empty_batch_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        globally_normalized_loss(torch.tensor(0.0), 0, 2)


def test_loading_requires_local_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="local"):
        load_model(tmp_path, torch.float32)


def test_random_config_is_reproducible_and_loads_as_local_pretrained(tmp_path):
    def match_pattern(pattern, name):
        return fnmatchcase(name, pattern)

    config = GPT2Config(vocab_size=17, n_embd=16, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=2)
    random_config = tmp_path / "tiny-gpt2.json"
    config.to_json_file(random_config)
    args = SimpleNamespace(fsdp_random_init=True, fsdp_model_config=random_config, seed=123)
    rng = torch.random.get_rng_state()
    master = load_model(args)
    compute = load_model(args, torch.bfloat16)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert tied_embeddings(master)
    assert tied_embeddings(compute)
    for a, b in zip(master.parameters(), compute.parameters(), strict=True):
        torch.testing.assert_close(a.bfloat16(), b, rtol=0, atol=0)
    assert _wrap_units(master) == ["transformer.h.0", "transformer.h.1"]
    with pytest.raises(ValueError, match="split a shared parameter"):
        _wrap_units(master, ["transformer.wte"], match=match_pattern)
    with pytest.raises(ValueError, match="did not match a submodule"):
        _wrap_units(master, ["does-not-exist"], match=match_pattern)
    with pytest.raises(ValueError, match="Nested"):
        _wrap_units(master, ["transformer.h.0*"], match=match_pattern)
    checkpoint = tmp_path / "checkpoint"
    master.save_pretrained(checkpoint)
    restored = load_model(checkpoint, torch.float32)
    assert tied_embeddings(restored)
    for a, b in zip(master.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
