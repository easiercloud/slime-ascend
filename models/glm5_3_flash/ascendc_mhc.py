"""GLM5-next mHC adapters for the CANN operators used by MindSpeed-Bridge."""

import torch


def mhc_pre_ascendc(x, weight, scale, bias, n, norm_eps, eps, iterations):
    from cann_ops_transformer.ops import mhc_pre_sinkhorn

    if n != 4 or iterations != 20:
        raise ValueError("CANN fused mHC requires 4 streams and 20 Sinkhorn iterations")
    if x.shape[-1] % n:
        raise ValueError("mHC stream width must divide the hidden dimension")
    hidden = x.shape[-1] // n
    streams = x.reshape(1, -1, n, hidden).contiguous()
    collapsed, post, residual = mhc_pre_sinkhorn(
        streams,
        weight.float().contiguous(),
        scale.float().contiguous(),
        bias.float().contiguous(),
        n,
        iterations,
        eps,
        norm_eps,
    )
    return (
        collapsed.reshape(*x.shape[:-1], hidden),
        post.reshape(*x.shape[:-1], n),
        residual.reshape(*x.shape[:-1], n, n),
    )


def mhc_post_ascendc(y, x, post, residual):
    from cann_ops_transformer.ops import mhc_post as cann_mhc_post

    n = post.shape[-1]
    hidden = y.shape[-1]
    if n != 4:
        raise ValueError("CANN fused mHC requires 4 streams")
    result = cann_mhc_post(
        x.reshape(1, -1, n, hidden).contiguous(),
        residual.reshape(1, -1, n, n).float().contiguous(),
        y.reshape(1, -1, hidden).contiguous(),
        post.reshape(1, -1, n).float().contiguous(),
    )
    if result.numel() != x.numel():
        raise RuntimeError("CANN mHC post returned an incompatible output")
    # Pipeline schedules release output storage and require a viewless tensor.
    # clone preserves autograd while removing the reshape view.
    return result.reshape_as(x).clone()


def mhc_pre(x, weight, scale, bias, n, norm_eps, eps, iterations):
    """NPU entry point; retain the reference fallback outside fused support."""
    if x.device.type == "npu" and x.dtype == torch.bfloat16 and n == 4 and iterations == 20:
        return mhc_pre_ascendc(x, weight, scale, bias, n, norm_eps, eps, iterations)
    from slime_plugins.models.glm5_next.ops import mhc_pre as reference_mhc_pre

    return reference_mhc_pre(x, weight, scale, bias, n, norm_eps, eps, iterations)


def mhc_post(y, x, post, residual):
    """NPU entry point with the same call signature as the GPU reference."""
    if x.device.type == "npu" and x.dtype == torch.bfloat16 and post.shape[-1] == 4:
        return mhc_post_ascendc(y, x, post, residual)
    from slime_plugins.models.glm5_next.ops import mhc_post as reference_mhc_post

    return reference_mhc_post(y, x, post, residual)
