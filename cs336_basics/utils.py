import os
import typing
import math

import torch
import torch.nn as nn
import numpy as np
from einops import rearrange


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    _logits = rearrange(logits, 'batch ... cls -> (batch ...) cls')
    _targets = rearrange(targets, 'batch ... -> (batch ...)')
    _max = torch.max(_logits, dim=-1, keepdim=True).values
    _logits = _logits - _max
    target_logits = _logits.gather(dim=1, index=_targets.unsqueeze(1)).squeeze(1)
    sum_logits = torch.log(torch.sum(torch.exp(_logits), dim=-1))
    loss = -target_logits + sum_logits

    return loss.mean()


def calculate_perplexity(cross_entropy_losses: torch.Tensor) -> torch.Tensor:
    return torch.exp(cross_entropy_losses)


def learning_rate_scheduler(step: int, lr_max: float, lr_min: float,
                            warmup_steps: int, cosine_steps: int) -> float:
    lr_t: float | None = None
    if step < warmup_steps:
        lr_t = step / warmup_steps * lr_max
    elif warmup_steps <= step <= cosine_steps:
        lr_t = (lr_min + 0.5 * (1 + math.cos((step - warmup_steps) / (cosine_steps - warmup_steps) * math.pi))
                *(lr_max - lr_min))
    else:
        lr_t = lr_min

    return lr_t


def gradient_clipping(params: typing.Iterable[torch.nn.Parameter], m: float, eps: float=1e-6) -> float:
    _norm = 0.0
    for p in params:
        if p.grad is not None:
            _norm += torch.sum(p.grad ** 2).item()
    _norm = _norm ** 0.5
    if _norm > m:
        clip_value = m / (_norm + eps)
        for p in params:
            if p.grad is not None:
                p.grad.data *= clip_value

    return _norm


def data_loading(x: np.ndarray, batch_size: int, context_length: int, device: str) \
        -> typing.Tuple[torch.Tensor, torch.Tensor]:
    data_length = x.shape[0]
    if data_length < context_length:
        raise ValueError('data_length is smaller than context_length')
    starts = np.random.randint(0, data_length - context_length, batch_size)
    inputs = np.stack([x[start: start + context_length] for start in starts], dtype=np.int64)
    labels = np.stack([x[start + 1: start + context_length + 1] for start in starts], dtype=np.int64)

    # [batch_size, context_length]
    return torch.from_numpy(inputs).to(device), torch.from_numpy(labels).to(device)


def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, iteration: int,
                    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]) -> None:
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'iteration': iteration,
    }, out)


def load_checkpoint(
        src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None=None
) -> int:
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint['model'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer'])

    return checkpoint['iteration']