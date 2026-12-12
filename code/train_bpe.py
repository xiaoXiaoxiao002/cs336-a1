import os
import json
from typing import Any

import numpy as np

from cs336_basics.bpe_tokenizer.train import train_bpe, write_vocab, write_merges, write_vocab_pkl, write_merges_pkl
from cs336_basics.bpe_tokenizer.tokenizer import BPETokenizer


SPECIAL_TOKENS = ["<|endoftext|>"]
TINYSTORIES_CONFIG = json.load(open("./code/config/bpe_tinystories_config.json", "r"))
OWT_CONFIG = json.load(open("./code/config/bpe_owt_config.json", "r"))
BPE_PATH = "./data/bpe/"
TOKEN_PATH = "./data/token/"
if not os.path.exists(BPE_PATH):
    os.mkdir(BPE_PATH)
if not os.path.exists(TOKEN_PATH):
    os.mkdir(TOKEN_PATH)


def output_any(config: Any) -> None:
    vocab, merges = train_bpe(config["train_data_path"], config["vocab_size"], SPECIAL_TOKENS)
    write_vocab(config["vocab_output_path"], vocab)
    write_vocab_pkl(config["vocab_output_path_pkl"], vocab)
    write_merges(config["merges_output_path"], merges)
    write_merges_pkl(config["merges_output_path_pkl"], merges)

    train_text = None
    print("start train tokenize...")
    print("reading text...")
    with open(config["train_data_path"], "r", encoding="utf-8") as f:
        train_text = f.read()
    print("tokenize text...")
    bpe_tokenizer = BPETokenizer(vocab, merges, SPECIAL_TOKENS)
    tokens = bpe_tokenizer.encode(train_text)
    np.save(config["train_token_output_path"], tokens)
    print("train data tokenize done.")
    del train_text
    del tokens

    valid_text = None
    print("start valid tokenize...")
    print("reading text...")
    with open(config["valid_data_path"], "r", encoding="utf-8") as f:
        valid_text = f.read()
    print("tokenize text...")
    tokens = bpe_tokenizer.encode(valid_text)
    np.save(config["valid_token_output_path"], tokens)
    print("valid data tokenize done.")


def read_from_file(config: Any) -> None:
    bpe_tokenizer = BPETokenizer.from_files(config["vocab_output_path_pkl"], config["merges_output_path_pkl"],
                                            SPECIAL_TOKENS)
    train_text = None
    print("start tokenize...")
    print("reading text...")
    with open(config["train_data_path"], "r", encoding="utf-8") as f:
        train_text = f.read()
    print("tokenize train text...")
    tokens = bpe_tokenizer.encode(train_text)
    # np.save('./data/token/tinystories_tokens_from_file.npy', tokens)
    np.save(config["train_token_output_path"], tokens)
    print("tokenize done.")
    del train_text
    del tokens

    valid_text = None
    print("start valid tokenize...")
    print("reading text...")
    with open(config["valid_data_path"], "r", encoding="utf-8") as f:
        valid_text = f.read()
    print("tokenize valid text...")
    tokens = bpe_tokenizer.encode(valid_text)
    # np.save('./data/token/tinystories_tokens_from_file.npy', tokens)
    np.save(config["valid_token_output_path"], tokens)
    print("tokenize done.")


def _check(npy_file1, npy_file2) -> None:
    npy1 = np.load(npy_file1)
    npy2 = np.load(npy_file2)

    assert np.array_equal(npy1, npy2), "not correct..."
    print("passing check!")


if __name__ == "__main__":
    # output_any(TINYSTORIES_CONFIG)
    # output_any(OWT_CONFIG)
    # read_from_file(TINYSTORY_CONFIG)
    _check(TINYSTORIES_CONFIG["train_token_output_path"], './data/token/tinystories_tokens_from_file.npy')
    # npy = np.load(TINYSTORIES_CONFIG["train_token_output_path"])
    # print(npy.shape)
    # print(npy[:1000])

