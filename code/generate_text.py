import json

import torch

from cs336_basics.bpe_tokenizer.tokenizer import BPETokenizer
from cs336_basics.transformer.transformerlm import TransformerLM
from cs336_basics.decode import generate_text


SPECIAL_TOKENS = ["<|endoftext|>"]


if __name__ == "__main__":
    config = json.load(open("./code/config/train_tinystories_model_config.json"))
    data_path = config["data_paths"]            # checkpoint_load为空字符串
    model_config = config["model_config"]
    optimizer_config = config["optimizer_config"]
    data_paths = config["data_paths"]

    model = TransformerLM(
        vocab_size=model_config["vocab_size"],
        context_length=model_config["context_length"],
        num_layers=model_config["num_layers"],
        d_model=model_config["d_model"],
        num_heads=model_config["num_heads"],
        d_ff=model_config["d_ff"],
        rope_theta=model_config["rope_theta"],
    )
    _ = load_checkpoint(data_paths["model_path"], model)
    # model.load_state_dict(torch.load(data_paths["model_path"])["model"])
    tokenizer = BPETokenizer.from_files(data_paths["vocab_path"], data_paths["merges_path"], SPECIAL_TOKENS)
    input_text = "Once upon a time"

    generated_text = generate_text(model, tokenizer, input_text, model_config["context_length"])
    print(generated_text)
