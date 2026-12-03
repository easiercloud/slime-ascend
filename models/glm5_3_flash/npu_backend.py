"""Ascend backend for the GLM5-next model.

KDA and causal convolution use AscendC forward/backward bridges. Gated
normalization shares the inference forward with a training backward; sparse attention uses CANN SparseFlashAttention.
CP exchanges sequence shards for head shards when the head count is divisible
by the CP size, and restores the local sequence layout after computation.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from megatron.core.tensor_parallel.mappings import all_to_all, gather_from_sequence_parallel_region

from .packed_sequence import packed_boundaries


def _packed_sequence_boundaries(cu, length):
    if length <= 0:
        raise ValueError("Packed input must contain at least one token")
    return packed_boundaries(cu if cu is not None else [0, length], length)


def _gather_sequence_shards(x, context):
    if context is None:
        return x
    return gather_from_sequence_parallel_region(x.transpose(0, 1).contiguous(), group=context.group).transpose(0, 1)


def _select_local_sequence_shard(x, context):
    if context is None:
        return x
    return x.chunk(context.group.size(), dim=1)[context.group.rank()].contiguous()


def _can_shard_heads(x, context):
    return context is not None and x.shape[0] == 1 and x.shape[2] % context.group.size() == 0


def _to_head_parallel(x, context):
    parts = x.chunk(context.group.size(), dim=2)
    return all_to_all(context.group, torch.cat(parts, dim=1).squeeze(0)).unsqueeze(0)


def _to_sequence_parallel(x, context):
    exchanged = all_to_all(context.group, x.squeeze(0)).unsqueeze(0)
    return torch.cat(exchanged.chunk(context.group.size(), dim=1), dim=2).contiguous()


def _select_local_head_shard(x, context):
    return x.chunk(context.group.size(), dim=0)[context.group.rank()].contiguous()


def build_cp_context(cu_seqlens, group, conv1d_kernel_size):
    return SimpleNamespace(cu_seqlens=cu_seqlens, group=group)


def _apply_causal_conv1d(x, weight, activation, cu):
    if x.dtype in (torch.bfloat16, torch.float16):
        from .ascendc_conv1d import causal_conv1d_ascendc

        return causal_conv1d_ascendc(x, weight, activation, cu)
    return _causal_conv1d_torch(x, weight, activation, cu)


def _causal_conv1d_torch(x, weight, activation, cu):
    outputs = []
    bounds = _packed_sequence_boundaries(cu, x.shape[1])
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        if start == end:
            continue
        part = x[:, start:end].transpose(1, 2)
        part = F.pad(part, (weight.shape[-1] - 1, 0))
        part = F.conv1d(part, weight[:, None], groups=weight.shape[0]).transpose(1, 2)
        if activation == "silu":
            part = F.silu(part)
        elif activation is not None:
            raise ValueError(f"Unsupported convolution activation: {activation}")
        outputs.append(part.to(x.dtype))
    return torch.cat(outputs, dim=1)


class ShortConvolution(torch.nn.Module):
    def __init__(self, hidden_size, kernel_size, bias=False, activation="silu"):
        super().__init__()
        if bias:
            raise ValueError("GLM5-next NPU convolution expects bias=False")
        self.kernel_size = (kernel_size,)
        self.activation = activation
        self.weight = torch.nn.Parameter(torch.empty(hidden_size, 1, kernel_size))
        torch.nn.init.normal_(self.weight, std=0.02)

    def forward(self, x, cu_seqlens=None):
        return _apply_causal_conv1d(x, self.weight.squeeze(1), self.activation, cu_seqlens), None


def causal_conv1d(x, weight, activation, cp_context):
    if _can_shard_heads(x, cp_context):
        out = _apply_causal_conv1d(
            _to_head_parallel(x, cp_context),
            _select_local_head_shard(weight, cp_context),
            activation,
            cp_context.cu_seqlens,
        )
        return _to_sequence_parallel(out, cp_context), None
    cu_seqlens = cp_context.cu_seqlens if cp_context is not None else None
    out = _apply_causal_conv1d(_gather_sequence_shards(x, cp_context), weight, activation, cu_seqlens)
    return _select_local_sequence_shard(out, cp_context), None
