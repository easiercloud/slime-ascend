"""Ascend vision adapters for numerical alignment with SGLang inference."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from transformers.models.glm_ocr.modeling_glm_ocr import (
    GlmOcrVisionAttention,
    apply_rotary_pos_emb_vision,
)

from .packed_sequence import packed_boundaries


class _VisionFIA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ends, scale):
        import torch_npu

        output = torch_npu.npu_fused_infer_attention_score(
            query=q,
            key=k,
            value=v,
            actual_seq_lengths=ends,
            actual_seq_lengths_kv=ends,
            scale=scale,
            num_heads=q.shape[1],
            num_key_value_heads=k.shape[1],
            sparse_mode=0,
            input_layout="TND",
        )[0]
        ctx.save_for_backward(q, k, v)
        ctx.ends = ends
        ctx.scale = scale
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        # FIA has no autograd kernel. Recompute the same unmasked, noncausal,
        # zero-dropout attention using training SDPA, then use its backward.
        # This preserves the mathematical Q/K/V gradients without allocating
        # an explicit full-sequence attention matrix in this adapter.
        q, k, v = ctx.saved_tensors
        gradients = [[], [], []]
        start = 0
        for end in ctx.ends:
            with torch.enable_grad():
                inputs = [x[start:end].detach().transpose(0, 1).unsqueeze(0).requires_grad_() for x in (q, k, v)]
                output = F.scaled_dot_product_attention(
                    *inputs,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=ctx.scale,
                )
                grads = torch.autograd.grad(
                    output,
                    inputs,
                    grad_output[start:end].transpose(0, 1).unsqueeze(0),
                )
            for parts, grad in zip(gradients, grads):
                parts.append(grad.squeeze(0).transpose(0, 1))
            start = end
        return *(torch.cat(parts, dim=0) for parts in gradients), None, None


def vision_fia(q, k, v, cu_seqlens, scale):
    """Packed TND attention, using the same FIA arguments as SGLang vision."""
    if q.shape[0] == 0:
        raise ValueError("Vision attention requires at least one token")
    bounds = packed_boundaries(cu_seqlens, q.shape[0])
    ends = tuple(b for a, b in zip(bounds, bounds[1:]) if b > a)
    return _VisionFIA.apply(q.contiguous(), k.contiguous(), v.contiguous(), ends, scale)


class Glm5NextVisionAttention(GlmOcrVisionAttention):
    def __init__(self, config, norm_cls=None):
        super().__init__(config)
        if norm_cls is not None:
            # Match SGLang's NPU Q/K epsilon without changing the GPU block.
            head_dim = config.hidden_size // config.num_heads
            self.q_norm = norm_cls(head_dim, config.rms_norm_eps)
            self.k_norm = norm_cls(head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
        # FIA supports BF16 and FP16 inputs and does not apply attention dropout.
        if hidden_states.dtype not in (torch.bfloat16, torch.float16) or (
            self.training and self.attention_dropout != 0
        ):
            return super().forward(hidden_states, cu_seqlens, position_embeddings, max_seqlen, **kwargs)
        length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(length, 3, self.num_heads, -1).unbind(1)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = position_embeddings
        # SGLang stores the visual RoPE cache in the activation dtype.
        # Round the tables at the same boundary before the FP32 rotation;
        # keep the differentiable Q/K path used by Transformers.
        cos, sin = cos.to(q.dtype), sin.to(k.dtype)
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        output = vision_fia(q, k, v, cu_seqlens, self.scaling)
        return self.proj(output.reshape(length, -1).contiguous())


class Glm5NextVisionLayerNorm(nn.LayerNorm):
    """Match inference LayerNorm precision while preserving checkpoint keys."""

    def forward(self, x):
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps,
        ).to(x.dtype)


def configure_vision_merger(self):
    self.post_projection_norm = Glm5NextVisionLayerNorm(self.post_projection_norm.normalized_shape, eps=1e-6)
    # Store one trainable matrix, in inference's [gate; up] order. No
    # weight concatenation or duplicated parameters in the forward path.
    assert self.gate_proj.bias is None and self.up_proj.bias is None
    self.gate_up_proj = nn.Linear(
        self.gate_proj.in_features,
        2 * self.gate_proj.out_features,
        bias=False,
        device=self.gate_proj.weight.device,
        dtype=self.gate_proj.weight.dtype,
    )
    with torch.no_grad():
        self.gate_up_proj.weight.copy_(torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0))
    del self.gate_proj, self.up_proj
    self.register_load_state_dict_pre_hook(_load_vision_merger_weights)


def _load_vision_merger_weights(
    module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
):
    # Preserve support for both HF separate weights and packed NPU checkpoints.
    packed = prefix + "gate_up_proj.weight"
    gate, up = prefix + "gate_proj.weight", prefix + "up_proj.weight"
    if packed not in state_dict and gate in state_dict and up in state_dict:
        state_dict[packed] = torch.cat((state_dict.pop(gate), state_dict.pop(up)), dim=0)


def configure_vision_rope(rotary):
    """Match inference's FP32 frequency table regardless of construction device."""
    with torch.device("cpu"):
        inv_freq, _ = rotary.compute_axial_rope_parameters(rotary.config, device="cpu")
    rotary.inv_freq = inv_freq.to(rotary.inv_freq.device)
    rotary.original_inv_freq = rotary.inv_freq.clone()
