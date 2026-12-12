import pickle
from typing import List, Dict, Tuple, Iterable, Iterator

from .pre_tokenizer import PreTokenizer


class BPETokenizer:
    def __init__(
            self,
            vocab: Dict[int, bytes],
            merges: List[Tuple[bytes, bytes]],
            special_tokens: List[str] | None=None
    ) -> None:
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens

        self.byte2id = {b: i for i, b in vocab.items()}
        self.pre_tokenizer = PreTokenizer(special_tokens)
        # 词缓存，存储计算过的token和id
        self.word2id_cache: Dict[bytes, List[int]] = {}

    @classmethod
    def from_files(
            cls,
            vocab_filepath: str,
            merges_filepath: str,
            special_tokens: List[str] | None=None
    ) -> 'BPETokenizer':
        """
        类方法：从序列化的词汇表文件、合并对列表文件（格式与你的BPE训练代码输出一致）
        以及特殊token列表中，构建并返回一个分词器实例
        """
        vocab, merges = None, None
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        if special_tokens:
            for special_token in special_tokens:
                byte_encoded_special_token = special_token.encode("utf-8")
                if byte_encoded_special_token not in set(vocab.values()):
                    vocab[len(vocab)] = byte_encoded_special_token

        return cls(vocab, merges, special_tokens)

    def _merge_token_to_ids(self, token_bytes: bytes) -> List[int]:
        """
        合并token字节列表，根据提供的合并对列表。按GPT-2规则找优先级最高的合并对
        1. 遍历当前字节列表的所有相邻对，找到可合并且ID最小的对
        2. 合并该对后，重新遍历，直到无合并对
        """
        cur_bytes = list(bytes([b]) for b in token_bytes)

        while len(cur_bytes) > 1:
            min_idx = None
            min_merge_pos = None
            best_pair = None

            for i, pair in enumerate(zip(cur_bytes[:-1], cur_bytes[1:])):
                # 找词汇表ID大小等价于找合并对顺序
                idx = self.byte2id.get(pair[0] + pair[1])
                if (idx is not None) and ((min_idx is None) or (idx < min_idx)):
                    min_idx = idx
                    min_merge_pos = i
                    best_pair = pair[0] + pair[1]
            if min_idx is None:
                break
            # 否则执行合并
            cur_bytes = cur_bytes[: min_merge_pos] + [best_pair] + cur_bytes[min_merge_pos + 2:]

        return [self.byte2id[b] for b in cur_bytes]

    def encode(self, text:str) -> List[int]:
        tokens = []
        byte_words = self.pre_tokenizer.pre_tokenizer(text)

        for byte_word in byte_words:
            # 这个词在词汇表中，直接映射
            if byte_word in self.byte2id:
                tokens.append(self.byte2id[byte_word])
            # 已经计算过就直接查缓存
            elif byte_word in self.word2id_cache:
                tokens.extend(self.word2id_cache[byte_word])
            # 不在词汇表中就进行合并
            else:
                token_ids = self._merge_token_to_ids(byte_word)
                self.word2id_cache[byte_word] = token_ids
                tokens.extend(token_ids)

        return tokens

    def encode_iterable(self, iterable:Iterable) -> Iterator[int]:
        word_iter = self.pre_tokenizer.pre_tokenizer_iter(iterable)
        for word in word_iter:
            if word in self.byte2id:
                yield self.byte2id[word]
            elif word in self.word2id_cache:
                yield from self.word2id_cache[word]
            else:
                token_ids = self._merge_token_to_ids(word)
                self.word2id_cache[word] = token_ids
                yield from token_ids

    def decode(self, ids: List[int]) -> str:
        text_bytes = b""
        for _id in ids:
            text_bytes += self.vocab[_id]

        return text_bytes.decode('utf-8', errors='replace')

