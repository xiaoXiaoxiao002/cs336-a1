import os
import typing
import time

import swanlab
from tqdm import tqdm
import numpy as np

import torch
import torch.nn as nn

from .utils import learning_rate_scheduler, gradient_clipping, data_loading, save_checkpoint, calculate_perplexity


CHECKPOINT_DIR = "./data/checkpoint"
MODEL_DIR = "./data/model"


def train(
        dataset_name: str,
        model: nn.Module,
        loss_fn: typing.Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        optimizer: torch.optim.Optimizer,
        _lr: float,
        _device: str,
        start_iter: int,
        train_config: typing.Dict[str, typing.Any],
        context_length: int,
        checkpoint_path: str,
        model_path: str,
        train_data: np.ndarray,
        valid_data: np.ndarray | None=None,
) -> None:
    batch_size = train_config["batch_size"]
    clip_value = train_config["clip_value"]
    log_freq = train_config["log_freq"]
    valid_freq = train_config["valid_freq"]
    valid_batch_size = train_config["valid_batch_size"]
    valid_batches = train_config["valid_batches"]
    checkpoint_freq = train_config["checkpoint_freq"]
    # 计算训练所需step
    total_tokens = train_data.shape[0]
    total_steps = int(train_config["epoch"] * total_tokens) // (batch_size * context_length)

    # 初始化swanlab
    swanlab.login(os.environ.get("SWANLAB_API_KEY"))
    swanlab.init(
        project="cs336-assignment1",
        workspace="xiaoXiao002",
        experiment_name=time.strftime("%Y%m%d%H%M%S", time.localtime()),
        config={
            "architecture": "Transformer",
            "dataset": dataset_name,
            "steps": total_steps,
        }
    )

    device = torch.device(_device)
    model.to(device)

    for step in tqdm(range(start_iter, total_steps + 1), desc="Training...", unit="step"):
        model.train()
        optimizer.zero_grad()
        train_inputs, train_labels = data_loading(train_data, batch_size, context_length, _device)
        lr = learning_rate_scheduler(
            step=step,
            lr_max=_lr,
            lr_min=_lr * 0.01,
            warmup_steps=int(total_steps * 0.05),
            cosine_steps=total_steps
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        logits = model(train_inputs)
        loss = loss_fn(logits, train_labels)
        loss.backward()

        grad_norm = gradient_clipping(model.parameters(), clip_value)
        optimizer.step()

        if valid_data is not None and step % valid_freq == 0:
            if not os.path.exists(CHECKPOINT_DIR):
                os.mkdir(CHECKPOINT_DIR)
            print("start validation...")
            valid_loss, valid_perplexity = evaluate(
                model=model,
                loss_fn=loss_fn,
                _device=_device,
                batch_size=valid_batch_size,
                context_length=context_length,
                valid_data=valid_data,
                valid_batches=valid_batches
            )
            print(f"validation finished. valid_loss: {valid_loss:.4f}")
            swanlab.log({"valid/loss": valid_loss, "valid/perplexity": valid_perplexity}, step=step)

        if step % checkpoint_freq == 0:
            print(f"checkpoint at step {step}.")
            save_checkpoint(model, optimizer, step, checkpoint_path.format(step))

        if step % log_freq == 0:
            swanlab.log({
                "train/loss": loss.item(),
                "train/perplexity": calculate_perplexity(loss).item(),
                "train/lr": lr,
                "train/grad_norm": grad_norm
            }, step=step)

    print(f"save final model at step {total_steps}.")
    if not os.path.exists(MODEL_DIR):
        os.mkdir(MODEL_DIR)
    save_checkpoint(model, optimizer, total_steps, model_path)
    print("training finished.")
    swanlab.finish()


def evaluate(
        model: nn.Module,
        loss_fn: typing.Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        _device: str,
        batch_size: int,
        context_length: int,
        valid_data: np.ndarray,
        valid_batches: int,
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        valid_loss = 0.0
        valid_perplexity = 0.0
        for _ in tqdm(range(valid_batches), desc="Validating...", unit="batch"):
            valid_inputs, valid_labels = data_loading(valid_data, batch_size, context_length, _device)
            logits = model(valid_inputs)
            loss = loss_fn(logits, valid_labels)
            valid_loss += loss.item()
            valid_perplexity += calculate_perplexity(loss).item()
        valid_loss /= valid_batches
        valid_perplexity /= valid_batches

        return valid_loss, valid_perplexity
