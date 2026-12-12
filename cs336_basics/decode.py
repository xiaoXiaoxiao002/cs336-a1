import torch
import torch.nn as nn

from cs336_basics.bpe_tokenizer.tokenizer import BPETokenizer
from cs336_basics.transformer.functions import softmax


def softmax_with_temperature(logits: torch.Tensor, temperature: float=0.7) -> torch.Tensor:
    return softmax(logits / temperature, dim=-1)


def top_p_sampling(logits_with_temperature: torch.Tensor, p: float) -> torch.Tensor:
    sorted_logits, sorted_indices = torch.sort(logits_with_temperature, descending=True)
    sorted_probs = softmax(sorted_logits, dim=-1)

    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    remove_probs = cumulative_probs > p
    remove_probs[..., 1:] = remove_probs[..., :-1].clone()
    remove_probs[..., 0] = False

    mask = torch.zeros_like(logits_with_temperature, dtype=torch.bool)
    mask.scatter_(dim=-1, index=sorted_indices, src=remove_probs)
    logits_mask = logits_with_temperature.masked_fill(mask, float("-inf"))
    probs = softmax(logits_mask, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)

    return next_token


def generate_text(model: nn.Module, tokenizer: BPETokenizer, text: str, context_length: int,
                  temperature: float=0.7) -> str:
    input_ids = tokenizer.encode(text)
    pre_token: int | None = None

    model.eval()
    with torch.no_grad():
        while pre_token != tokenizer.byte2id[b"<|endoftext|>"] and len(input_ids) <= context_length:
            input_tensor = torch.tensor([input_ids], dtype=torch.long)
            out = model(input_tensor)

            last_out = out[:, -1, :]
            logits_with_temperature = last_out / temperature
            pre_token = top_p_sampling(logits_with_temperature, p=0.8).item()
            input_ids.append(pre_token)
        final_text = tokenizer.decode(input_ids)

    return final_text