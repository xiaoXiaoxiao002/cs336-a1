import math
from typing import Iterable

import torch
from math import sqrt

from einops import einsum, rearrange


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def glu(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, need_sigmoid: bool=False) -> torch.Tensor:
    if need_sigmoid:
        return torch.sigmoid(
            einsum(x, W1, 'batch_size ... in_features, out_features in_features -> batch_size ... out_features')
        ) * einsum(x, W2, 'batch_size ... in_features, out_features in_features -> batch_size ... out_features')
    else:
        return einsum(x, W1, 'batch_size ... in_features, out_features in_features -> batch_size ... out_features') \
            * einsum(x, W2, 'batch_size ... in_features, out_features in_features -> batch_size ... out_features')


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    _max = torch.max(x, dim=dim, keepdim=True).values
    _exp = torch.exp(x - _max)  # 减去最大值，防止上溢出

    return _exp / torch.sum(_exp, dim=dim, keepdim=True)


def scaled_dot_product_attention(
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None=None
) -> torch.Tensor:
    q_k = einsum(Q, K, 'batch ... n d_k, batch ... m d_k ->batch ... n m')
    d_k = Q.shape[-1]
    q_k /= sqrt(d_k)
    if mask is not None:
        q_k = q_k.masked_fill(mask == 0, float('-inf'))
    attn_weights = softmax(q_k, dim=-1)
    attn = einsum(attn_weights, V, 'batch ... n m, batch ... m d_v -> batch ... n d_v')

    return attn
