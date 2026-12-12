import math
from typing import Callable, Optional, Any, Iterator

import torch
from torch.nn.parameter import Parameter
from torch.optim import Optimizer


class AdamW(Optimizer):
    def __init__(self, params: Iterator[Parameter], lr: float, weight_decay: float,
                 betas: tuple[float, float]=(0.9, 0.95), eps: float=1e-8) -> None:
        defaults = {
            'betas': betas,
            'eps': eps,
            'lr': lr,
            'weight_decay': weight_decay,
        }
        super(AdamW, self).__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None) -> Any:
        loss = None if closure is None else closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            eps = group['eps']
            lr = group['lr']
            weight_decay = group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 1
                    state['m'] = torch.zeros_like(p.data)
                    state['v'] = torch.zeros_like(p.data)
                step = state['step']
                grad = p.grad.data
                state['m'] = beta1 * state['m'] + (1 - beta1) * grad
                state['v'] = beta2 * state['v'] + (1 - beta2) * grad ** 2
                lr_t = lr * math.sqrt(1 - beta2 ** step) / (1 - beta1 ** step)
                p.data -= lr_t * state['m'] / (torch.sqrt(state['v']) + eps)
                p.data -= lr * weight_decay * p.data
                state['step'] += 1

        return loss
