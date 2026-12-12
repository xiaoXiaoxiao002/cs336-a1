from typing import List, Dict, Tuple


FILE_PATH = "test_text.txt"
SPECIAL_TOKEN = ["<|endoftext|>"]
NUM_MERGES = 6


def pre_tokenizer(text: str, special_tokens: List[str]) -> Dict[Tuple[str], int]:
    split_words = text.split()
    pre_tokenization = {}

    for word in split_words:
        if word in special_tokens:
            pre_tokenization[(word, )] = pre_tokenization.get((word, ), 0) + 1
        else:
            pre_tokenization[(word)] = pre_tokenization.get((word), 0) + 1

    return pre_tokenization


def get_pair_tokenizer(input: Dict[Tuple[str], int]) -> Dict[Tuple[str], int]:
    pair_tokenizer = {}
    for word, count in input.items():
        for i in range(len(word) - 1):
            left_char = word[i]
            right_char = word[i + 1]
            pair = (left_char, right_char)
            pair_tokenizer[pair] = pair_tokenizer.get(pair, 0) + count

    return pair_tokenizer


def find_key(input: Dict[Tuple[str], int]) -> Tuple[str, ...]:
    max_value = max(input.values())
    max_key = [k for k, v in input.items() if v == max_value]

    return max(max_key)


def merge(vocab: Dict[Tuple[str], int], pair_to_merge: Tuple[str, ...]) -> Dict[Tuple[str], int]:
    new_vocab = {}
    for word, count in vocab.items():
        new_vocab[merge_single_word(word, pair_to_merge)] = count

    return new_vocab


def merge_single_word(word_tuple: Tuple[str], pair: Tuple[str, ...]) -> Tuple[str, ...]:
    new_word = list()
    i = 0
    while i < len(word_tuple):
        if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i + 1]) == pair:
            new_word.append(word_tuple[i] + word_tuple[i + 1])
            i += 2
        else:
            new_word.append(word_tuple[i])
            i += 1

    return tuple(new_word)


if __name__ == "__main__":
    text = open(FILE_PATH, "r", encoding="utf-8").read()
    # print(text)

    vocab = pre_tokenizer(text, SPECIAL_TOKEN)
    # print(vocab)
    for i in range(NUM_MERGES):
        print('-' * 25)
        print(f"Merge {i + 1}:")
        # 统计字节对频率
        pair_tokenizer = get_pair_tokenizer(vocab)
        print(f"pair_tokenizer: {pair_tokenizer}")
        if not pair_tokenizer:
            break
        max_pair = find_key(pair_tokenizer)
        # 合并出现次数最多的字节对
        vocab = merge(vocab, max_pair)
        print(f"Max pair: {max_pair}")
        print(f"After merge: {vocab}\n")
    print(f"Final vocab: {vocab}")