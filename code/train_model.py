import json

import numpy as np

import torch

from cs336_basics.transformer.transformerlm import TransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.utils import load_checkpoint, cross_entropy
from cs336_basics.train import train


if __name__ == "__main__":
    config = json.load(open("./code/config/train_tinystories_model_config.json"))
    data_path = config["data_paths"]            # checkpoint_load为空字符串
    model_config = config["model_config"]
    optimizer_config = config["optimizer_config"]
    train_config = config["train_config"]
    dataset_name = config["dataset"]

    _device = "cuda" if torch.cuda.is_available() else "cpu"

    model = TransformerLM(
        vocab_size=model_config["vocab_size"],
        context_length=model_config["context_length"],
        num_layers=model_config["num_layers"],
        d_model=model_config["d_model"],
        num_heads=model_config["num_heads"],
        d_ff=model_config["d_ff"],
        rope_theta=model_config["rope_theta"],
    )
    optimizer = AdamW(
        params=model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"]
    )

    start_iter = 1
    if data_path["checkpoint_load"]:
        start_iter = load_checkpoint(data_path["checkpoint_load"], model, optimizer)
        print(f"Load checkpoint from {data_path['checkpoint_load']}, start iteration: {start_iter}")

    train_data = np.load(data_path["train_data"], mmap_mode="r")
    valid_data = None
    if data_path["valid_data"]:
        valid_data = np.load(data_path["valid_data"], mmap_mode="r")

    train(
        dataset_name=dataset_name,
        model=model,
        loss_fn=cross_entropy,
        optimizer=optimizer,
        _lr=optimizer_config["learning_rate"],
        _device=_device,
        start_iter=start_iter,
        train_config=train_config,
        context_length=model_config["context_length"],
        checkpoint_path=data_path["checkpoint_save"],
        model_path=data_path["model_path"],
        train_data=train_data,
        valid_data=valid_data,
    )