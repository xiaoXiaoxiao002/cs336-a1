import os
import multiprocessing
from collections import defaultdict
from typing import Dict, List, Tuple, BinaryIO, Set, Any, DefaultDict, Iterable, Iterator, Optional, Pattern

from tqdm import tqdm
import regex as re


def process_chunk(args) -> Dict[Tuple[bytes, ...], int]:
    """
    多进程并行，单个进程处理一个文本块，返回该块的独立词频统计
    注：所有依赖的参数都要显式传入（多进程无法共享实例属性）
    """
    assert len(args) == 6, ("args must contain corpus_path, start, end, special_tokens,"
                            " special_splitter_pattern, word_splitter_pattern")
    corpus_path, start, end, special_tokens, special_splitter_pattern, word_splitter_pattern = args
    chunk = None
    # 读取并解码当前块
    with open(corpus_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

    return PreTokenizer._pre_tokenizer(
        chunk, special_tokens, special_splitter_pattern, word_splitter_pattern
    )


class PreTokenizer:
    def __init__(self, special_tokens: Optional[List[str]]=None):
        self.special_tokens = sorted(
            special_tokens,
            key=lambda x: len(x),
            reverse=True  # 长token在前
        ) if special_tokens else []
        # 确保特殊token被正确处理
        self.special_splitter = re.compile(
            f'({"|".join(re.escape(s) for s in self.special_tokens) if self.special_tokens else r"(?!)"})'
        )
        # 作业文档提供的预分词正则表达式
        self.word_splitter = re.compile(
            r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        )

        self.word_counts: Dict[Tuple[bytes, ...], int] = {}

    def _find_chunk_boundaries(
            self,
            file: BinaryIO,
            desired_num_chunks: int,
            split_special_token: bytes,
    ) -> list[int]:
        """
        Chunk the file into parts that can be counted independently.
        May return fewer chunks if the boundaries end up overlapping.
        """
        assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

        # Get total file size in bytes
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)

        chunk_size = file_size // desired_num_chunks

        # Initial guesses for chunk boundary locations, uniformly spaced
        # Chunks start on previous index, don't include last index
        chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
        chunk_boundaries[-1] = file_size

        mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

        for bi in range(1, len(chunk_boundaries) - 1):
            initial_position = chunk_boundaries[bi]
            file.seek(initial_position)  # Start at boundary guess
            while True:
                mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

                # If EOF, this boundary should be at the end of the file
                if mini_chunk == b"":
                    chunk_boundaries[bi] = file_size
                    break

                # Find the special token in the mini chunk
                found_at = mini_chunk.find(split_special_token)
                if found_at != -1:
                    chunk_boundaries[bi] = initial_position + found_at
                    break
                initial_position += mini_chunk_size

        # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
        return sorted(set(chunk_boundaries))

    @staticmethod
    def _pre_tokenizer(text: str, special_tokens: List[str], special_splitter: Pattern, word_splitter: Pattern) \
            -> Dict[Tuple[bytes, ...], int]:
        """
        对文本进行预分词，辅助构建词频统计
        """
        word_counts = {}
        parts = special_splitter.split(text)

        for part in parts:
            if part in special_tokens:        # 特殊token
                token_bytes = part.encode('utf-8')
                word_tuple = (token_bytes, )
                word_counts[word_tuple] = word_counts.get(word_tuple, 0) + 1
            elif part:                             # 普通token
                for match in word_splitter.finditer(part):
                    token_bytes = match.group(0).encode('utf-8')
                    word_tuple = tuple(bytes([b]) for b in token_bytes)
                    word_counts[word_tuple] = word_counts.get(word_tuple, 0) + 1

        return word_counts

    def read_corpus(self, corpus_path: str, num_workers: int=8) -> Dict[Tuple[bytes, ...], int]:
        """
        读取corpus文件，构建词汇表的词频统计，单进程
        """
        num_workers = num_workers or multiprocessing.cpu_count()
        corpus_with_boundaries = None
        with open(corpus_path, "rb") as f:
            corpus_with_boundaries = self._find_chunk_boundaries(
                f, 128, b"<|endoftext|>")
            # 单进程
            # for start, end in tqdm(zip(corpus_with_boundaries[:-1], corpus_with_boundaries[1:]), desc="Reading corpus chunks"):
            #     f.seek(start)
            #     chunk = f.read(end - start).decode("utf-8", errors="ignore")
            #     chunk_word_counts = self._pre_tokenizer(
            #         chunk, self.special_tokens, self.special_splitter, self.word_splitter
            #     )
            #     for word_tuple, count in chunk_word_counts.items():
            #         self.word_counts[word_tuple] = self.word_counts.get(word_tuple, 0) + count
        tasks = []
        for start, end in zip(corpus_with_boundaries[: -1], corpus_with_boundaries[1:]):
            tasks.append((
                corpus_path,
                start,
                end,
                self.special_tokens,
                self.special_splitter,
                self.word_splitter
            ))
        with multiprocessing.Pool(processes=num_workers) as pool:
            # imap_unordered：任务完成即返回，进度条更流畅
            chunk_results = list(tqdm(
                pool.imap_unordered(process_chunk, tasks),
                total=len(tasks),
                desc="Processing corpus chunks in parallel"
            ))
        for chunk_word_counts in chunk_results:
            for word_tuple, count in chunk_word_counts.items():
                self.word_counts[word_tuple] = self.word_counts.get(word_tuple, 0) + count

        return self.word_counts

    def pre_tokenizer(self, text: str) -> List[bytes]:
        """
        将输入文本进行预分词，返回分词后的字节列表
        """
        pre_tokenized = []
        parts = self.special_splitter.split(text)

        for part in parts:
            if part in self.special_tokens:        # 特殊token
                token_bytes = part.encode('utf-8')
                pre_tokenized.append(token_bytes)
            else:                                  # 普通token
                for match in self.word_splitter.finditer(part):
                    token_bytes = match.group(0).encode('utf-8')
                    pre_tokenized.append(token_bytes)

        return pre_tokenized

    def pre_tokenizer_iter(self, texts: Iterable[str]) -> Iterator[bytes]:
        for text in texts:
            yield from self.pre_tokenizer(text)


def get_pair_frequencies(input: Dict[Tuple[bytes, ...], int]) -> Dict[Tuple[bytes, bytes], int]:
    output = {}
    for word, count in input.items():
        for i in range(len(word) - 1):
            left_char = word[i]
            right_char = word[i + 1]
            pair = (left_char, right_char)
            output[pair] = output.get(pair, 0) + count

    return output


def get_freqs_pairs_words(input: Dict[Tuple[bytes, ...], int]) \
        -> tuple[DefaultDict[Any, int], DefaultDict[Any, List], DefaultDict[Any, Set]]:
    pair2words = defaultdict(list)
    word2pairs = defaultdict(set)
    pair_freqs = defaultdict(int)
    for word, count in input.items():
        pairs = set()
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pairs.add(pair)
            pair_freqs[pair] += count
            pair2words[pair].append(word)
        word2pairs[word] = pairs

    for pair in pair2words:
        pair2words[pair] = list(set(pair2words[pair]))

    return pair_freqs, pair2words, word2pairs


def find_key(input: Dict[Tuple[bytes, bytes], int]) -> Tuple[bytes, bytes]:
    max_value = max(input.values())
    max_key = [k for k, v in input.items() if v == max_value]

    return max(max_key)


if __name__ == '__main__':
    pretok = PreTokenizer(special_tokens=['<|endoftext|>'])
    result = pretok.pre_tokenizer("臓")
    print(result)
    print(type(result[0]))