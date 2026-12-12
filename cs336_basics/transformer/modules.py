from math import sqrt

import torch
import torch.nn as nn
from einops import einsum, reduce, rearrange
from numpy.conftest import dtype

from .functions import silu, scaled_dot_product_attention


class Linear(nn.Module):
    def __init__(
            self,
            in_features: int,
            out_features: int,
            device: torch.device | None=None,
            dtype: torch.dtype | None=None
    ) -> None:
        super(Linear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.W = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))

        # 参数初始化
        std = sqrt(2.0 / (in_features + out_features))
        torch.nn.init.trunc_normal_(self.W, mean=0.0, std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.W, 'batch_size ... in_features, out_features in_features -> batch_size ... out_features')


class Embedding(nn.Module):
    def __init__(
            self,
            num_embeddings: int,
            embedding_dim: int,
            device: torch.device | None=None,
            dtype: torch.dtype | None=None
    ):
        super(Embedding, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weights = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))

        torch.nn.init.trunc_normal_(self.weights, mean=0.0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        b = token_ids.size(0)

        return torch.stack([torch.index_select(self.weights, dim=0, index=token_ids[i]) for i in range(b)])


class RMSNorm(nn.Module):
    def __init__(
            self,
            d_model: int,
            eps: float=1e-5,
            device: torch.device | None=None,
            dtype: torch.dtype | None=None
    ) -> None:
        super(RMSNorm, self).__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入x: shape=(batch_size, sequence_length, d_model)
        """
        in_dtype = x.dtype
        x = x.to(dtype=torch.float32)
        rms = self._rms(x)
        out = x / rms * self.weight

        return out.to(dtype=in_dtype)

    def _rms(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(
            reduce(x ** 2, 'batch_size ... in_features -> batch_size ... 1', 'mean') + self.eps
        )


class SwiGLU(nn.Module):
    def __init__(
            self,
            d_model: int,
            d_ff: int |None=None,
            device: torch.device | None=None,
            dtype: torch.dtype | None=None
    ) -> None:
        super(SwiGLU, self).__init__()
        self.d_model = d_model
        _d_ff = int(d_model * 8 / 3)
        if d_ff:
            _d_ff = d_ff
        self.d_ff = (_d_ff + 63) // 64 * 64

        self.linear1 = Linear(in_features=self.d_model, out_features=self.d_ff, device=device, dtype=dtype)
        self.linear2 = Linear(in_features=self.d_ff, out_features=self.d_model, device=device, dtype=dtype)
        self.linear3 = Linear(in_features=self.d_model, out_features=self.d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.linear1(x)
        x1 = silu(x1)
        x3 = self.linear3(x)
        x_glu = x1 * x3
        out = self.linear2(x_glu)

        return out


# class RotaryPositionalEmbedding(nn.Module):
#     def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None=None) -> None:
#         super(RotaryPositionalEmbedding, self).__init__()
#         self.theta = theta
#         self.d_k = d_k
#         self.max_seq_len = max_seq_len
#         self.device = device
#
#         self.register_buffer("rope_matrix", self._calculate_rope_matrix(), persistent=False)
#
#     def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
#         _x = rearrange(x, "... seq_len (d two) -> ... seq_len d two", two=2).float().contiguous()
#         _x = torch.view_as_complex(_x)
#         rope_pos = self.rope_matrix[token_positions]
#         _x = torch.view_as_real(_x * rope_pos)
#         out = rearrange(_x, "... seq_len d two -> ... seq_len (d two)", two=2).contiguous()
#
#         return out.to(dtype=x.dtype)
#
#     def _calculate_rope_matrix(self):
#         seq_idx = torch.arange(0, self.max_seq_len, device=self.device)
#         theta_k = 1.0 / self.theta ** (torch.arange(0, self.d_k, 2, device=self.device) / self.d_k)
#         theta_ik = einsum(seq_idx, theta_k, 'seq_len, d -> seq_len d')  # [max_seq_len, d_k // 2]
#
#         return torch.polar(torch.ones_like(theta_ik), theta_ik)         # [max_seq_len, d_k // 2]


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None=None) -> None:
        super(RotaryPositionalEmbedding, self).__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device

        seq_idx = torch.arange(0, self.max_seq_len, device=self.device)
        theta_k = 1.0 / self.theta ** (torch.arange(0, self.d_k, 2, device=self.device) / self.d_k)
        theta_ik = einsum(seq_idx, theta_k, 'seq_len, d -> seq_len d')  # [max_seq_len, d_k // 2]

        self.rope_sin = torch.sin(theta_ik)
        self.rope_cos = torch.cos(theta_ik)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *_, seq_len, d_k = x.shape
        _x = rearrange(x, '... (d two) -> ... d two', two=2)
        x_even, x_odd = torch.unbind(_x, dim=-1)    # 偶数，奇数
        x_even_rope = (einsum(x_even, self.rope_cos[:seq_len], '... d, ... d -> ... d')
                       - einsum(x_odd, self.rope_sin[:seq_len], '... d, ... d -> ... d'))
        x_odd_rope = (einsum(x_odd, self.rope_cos[:seq_len], '... d, ... d -> ... d')
                      + einsum(x_even, self.rope_sin[:seq_len], '... d, ... d -> ... d'))

        _x_rope = torch.stack([x_even_rope, x_odd_rope], dim=-1)
        _x_rope = rearrange(_x_rope, '... d two -> ... (d two)', two=2)

        return _x_rope


class MultiHeadSelfAttention(nn.Module):
    def __init__(
            self,
            d_model: int,
            num_heads: int,
            device: torch.device | None=None,
            dtype: torch.dtype | None=None
    ) -> None:
        super(MultiHeadSelfAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.qkv_proj = Linear(
            in_features=d_model,
            out_features=self.num_heads * self.d_k * 3,
            device=device,
            dtype=dtype
        )
        self.o_proj = Linear(
            in_features=self.d_model,
            out_features=self.num_heads * self.d_k,
            device=device,
            dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入x: shape=(batch_size, ..., seq_len, d_model)
        """
        seq_len = x.shape[-2]
        qkv = self.qkv_proj(x)  # [batch_size, ..., seq_len, num_heads * d_k * 3]
        Q, K, V = rearrange(
            qkv,
            '... seq_len (three num_heads d_k) -> three ... num_heads seq_len d_k',
            three=3,
            num_heads=self.num_heads,
            d_k=self.d_k
        )                       # [batch_size, ..., seq_len, num_heads, d_k]

        # mask and calculate attn
        attn = self._calculate_attn_weights(Q, K, V, seq_len, device=x.device)
        out = self.o_proj(attn)

        return out

    @staticmethod
    def _calculate_attn_weights(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                                seq_len: int, device: torch.device|None=None) -> torch.Tensor:
        # mask
        mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool)).to(device=device)
        attn = scaled_dot_product_attention(Q, K, V, mask=mask)

        return rearrange(attn, '... num_heads seq_len d_k -> ... seq_len (num_heads d_k)')


class MultiHeadSelfAttentionWithRoPE(MultiHeadSelfAttention):
    def __init__(
            self,
            d_model: int,
            num_heads: int,
            max_seq_len: int,
            theta: float,
            device: torch.device | None=None,
            dtype: torch.dtype | None=None
    ) -> None:
        super(MultiHeadSelfAttentionWithRoPE, self).__init__(d_model, num_heads, device, dtype)
        self.rope = RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[-2]
        qkv = self.qkv_proj(x)  # [batch_size, ..., seq_len, num_heads * d_k * 3]
        Q, K, V = rearrange(
            qkv,
            '... seq_len (three num_heads d_k) -> three ... num_heads seq_len d_k',
            three=3,
            num_heads=self.num_heads,
            d_k=self.d_k
        )  # [batch_size, ..., num_heads, seq_len, d_k]

        # apply rope
        Q = self.rope(Q)
        K = self.rope(K)

        # mask
        attn = self._calculate_attn_weights(Q, K, V, seq_len, device=x.device)
        out = self.o_proj(attn)

        return out


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 max_seq_len: int, theta: float, device: torch.device | None=None,
                 dtype: torch.dtype | None=None) -> None:
        super(TransformerBlock, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        self.attn = MultiHeadSelfAttentionWithRoPE(
            d_model=d_model,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            theta=theta,
            device=device,
            dtype=dtype
        )
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)
        self.norm1 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.norm2 = RMSNorm(d_model=d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.attn(self.norm1(x))
        _x = x + attn
        ffn = self.ffn(self.norm2(_x))

        return ffn + _x
