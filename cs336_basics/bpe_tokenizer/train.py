import pickle
from typing import List, Tuple, Dict
import json

from .pre_tokenizer import PreTokenizer, get_pair_frequencies, find_key


SPECIAL_TOKENS = ["<|endoftext|>"]
TINYSTORIES_TRAIN_PATH = "../../data/TinyStoriesV2-GPT4-train.txt"
TINYSTORIES_VALID_PATH = "../../data/TinyStoriesV2-GPT4-valid.txt"
OWT_TRAIN_PATH = "../../data/owt_train.txt"
OWT_VALID_PATH = "../../data/owt_valid.txt"


def _merge_single_word(
        word_tuple: Tuple[bytes, ...],
        pair_to_merge: Tuple[bytes, ...]
) -> Tuple[bytes, ...]:
    new_word = list()
    i = 0
    _length = len(word_tuple)
    while i < _length:
        if i < _length - 1 and (word_tuple[i], word_tuple[i + 1]) == pair_to_merge:
            new_word.append(word_tuple[i] + word_tuple[i + 1])
            i += 2
        else:
            new_word.append(word_tuple[i])
            i += 1

    return tuple(new_word)


def write_vocab(output_path: str, vocab: Dict[int, bytes]) -> None:
    _vocab = {
        v.decode('latin-1') if isinstance(v, bytes) else v: k
        for k, v in vocab.items()
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(_vocab, f, ensure_ascii=True, indent=4)


def write_vocab_pkl(output_path: str, vocab: Dict[int, bytes]) -> None:
    with open(output_path, "wb") as f:
        pickle.dump(vocab, f)


def write_merges(output_path: str, merges: List[Tuple[bytes, bytes]]) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        for merge in merges:
            f.write(f"{merge[0].decode('latin-1')} {merge[1].decode('latin-1')}\n")


def write_merges_pkl(output_path: str, merges: List[Tuple[bytes, bytes]]) -> None:
    with open(output_path, "wb") as f:
        pickle.dump(merges, f)


def train_bpe(input_path: str, vocab_size: int, special_tokens: List[str]) \
    -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    """
    训练一个 BPE 模型

    Args:
        input_path: 训练数据路径
        vocab_size: 词汇表大小，包括初始化的byte词表、合并生成的词汇项以及特殊token
        special_tokens: 特殊token列表

    Returns:
        vocab: 词汇表，整数到字节的映射，键为token id，值为token字节序列
        merges: 训练产生的BPE合并对列表，每个列表项是一个字节元组(<token1>, <token2>)，
                表示<token1>与<token2>被合并；合并对需按生成顺序排列
    """
    vocab: Dict[int, bytes] = {}
    merges: List[Tuple[bytes, bytes]] = []

    # 1. 初始化词汇表，首先加入特殊token，而后加入0-255的基础byte词汇表
    cur_id = 0
    for special_token in special_tokens:
        vocab[cur_id] = special_token.encode("utf-8")
        cur_id += 1
    for i in range(256):
        vocab[cur_id] = bytes([i])
        cur_id += 1

    # 2. 读取数据，进行预分词
    pre_tokenizer = PreTokenizer(special_tokens=special_tokens)
    word_counts = pre_tokenizer.read_corpus(input_path)

    # 3. BPE合并
    merge_epoches = vocab_size - len(vocab)
    pair_freqs = get_pair_frequencies(word_counts)
    for i in range(merge_epoches):
        if not pair_freqs:
            break

        max_pair = find_key(pair_freqs)
        merges.append(max_pair)
        words_to_update = {}

        for word, count in word_counts.items():
            has_pair = False
            for j in range(len(word) - 1):
                if (word[j], word[j + 1]) == max_pair:
                    has_pair = True
                    break
            if not has_pair:
                continue
            # 1) 删除旧词的频率
            for j in range(len(word) - 1):
                old_pair = (word[j], word[j + 1])
                pair_freqs[old_pair] -= count
                if pair_freqs[old_pair] == 0:
                    del pair_freqs[old_pair]
            # 2) 合并生成新词
            new_word = _merge_single_word(word, max_pair)
            words_to_update[word] = (new_word, count)
            # 3) 更新词的频率
            for j in range(len(new_word) - 1):
                new_pair = (new_word[j], new_word[j + 1])
                pair_freqs[new_pair] = pair_freqs.get(new_pair, 0) + count

        # 4) 更新词频字典
        for old_word, (new_word, count) in words_to_update.items():
            del word_counts[old_word]
            word_counts[new_word] = word_counts.get(new_word, 0) + count

        # 5) 更新词汇表
        new_token_bytes = max_pair[0] + max_pair[1]
        vocab[cur_id] = new_token_bytes
        cur_id += 1

    # write_vocab("./cs336_basics/bpe_tokenizer/test_vocab.txt", vocab)

    return vocab, merges
