import regex as re
from typing import List, Tuple, Dict


TEST_STRING = "the cat ate"
VOCAB = {
  0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't',
  6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'
}
MERGES = [(b't', b'h'), (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b' a', b't')]
WORD_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
WORD_SPLITTER = re.compile(WORD_PATTERN)


def pre_tokenizer(text: str) -> List[bytes]:
    pre_tokenized = []
    for match in WORD_SPLITTER.finditer(text):
        token_bytes = match.group(0).encode('utf-8')
        word_list = list(bytes([b]) for b in token_bytes)
        pre_tokenized.extend(word_list)

    return pre_tokenized


def merge_token(token_bytes: List[bytes], merges: List[Tuple[bytes, bytes]]) -> List[bytes]:
    cur_bytes = token_bytes.copy()
    cnt = 1

    changed = True
    while changed:
        print(f'before merge {cnt}: {cur_bytes}...')
        changed = False
        for merge_pair in merges:
            p0, p1 = merge_pair
            _length = len(cur_bytes)
            for i in range(_length - 1):
                if cur_bytes[i] == p0 and cur_bytes[i + 1] == p1:
                    merged_byte = p0 + p1
                    cur_bytes = cur_bytes[: i] + [merged_byte] + cur_bytes[i + 2:]
                    changed = True
                    break
            if changed:
                break
        print(f'after merge {cnt}: {cur_bytes}...')
        cnt += 1

    return cur_bytes


def encode(text: str, vocab: Dict[int, bytes], merges: List[Tuple[bytes, bytes]]) -> None:
    pre_tokenized = pre_tokenizer(text)
    encoded = []
    bytes2id = {b: i for i, b in vocab.items()}

    print('-' * 25)
    print(f'start encode: {pre_tokenized}...')
    print('first, merge token...')
    merge_bytes = merge_token(pre_tokenized, merges)
    print('merge finished')
    for b in merge_bytes:
        encoded.append(bytes2id[b])
    print(f'now encoded: {encoded}\n')


if __name__ == '__main__':
    encode(TEST_STRING, VOCAB, MERGES)
