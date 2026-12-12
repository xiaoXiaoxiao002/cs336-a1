import torch
import torch.nn as nn

from .modules import TransformerBlock, Linear, Embedding, RMSNorm
from .functions import softmax


class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, num_layers: int, d_model: int,
                 num_heads: int, d_ff: int, rope_theta: float) -> None:
        super(TransformerLM, self).__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers

        self.embedding = Embedding(self.vocab_size, d_model)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta) for _ in range(self.num_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.linear = Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: [batch_size, sequence_length]
        """
        _x = self.embedding(x)
        for transformer_block in self.transformer_blocks:
            _x = transformer_block(_x)
        _x = self.norm(_x)
        _x = self.linear(_x)

        return _x


