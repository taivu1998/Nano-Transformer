from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
try:
    import regex as re
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
except ModuleNotFoundError:
    import re
    # Fallback pattern for environments without the third-party `regex` package.
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""

from .gpt2 import gpt2_bytes_to_unicode


PAT_RE = re.compile(PAT)


class Tokenizer:
    def __init__(
            self, 
            vocab: dict[int, bytes],
            merges: list[tuple[bytes, bytes]],
            special_tokens: list[str] | None = None,
        ):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.special_tokens_set = set(self.special_tokens)
        self.bytes_to_token_id = {v: k for k, v in vocab.items()}
        if not self.special_tokens:
            self.splitter = None
        else:
            escaped = [re.escape(t) for t in sorted(self.special_tokens, key=lambda token: (-len(token), token))]
            self.splitter = re.compile("(" + "|".join(escaped) + ")")


    @classmethod
    def from_files(
            cls, 
            vocab_filepath, 
            merges_filepath, 
            special_tokens=None,
        ):
        gpt2_byte_decoder = {v: k for k, v in gpt2_bytes_to_unicode().items()}
    
        with open(vocab_filepath, encoding="utf-8") as f:
            gpt2_vocab = json.load(f)
            vocab = {
                gpt2_vocab_index: bytes([gpt2_byte_decoder[token] for token in gpt2_vocab_item])
                for gpt2_vocab_item, gpt2_vocab_index in gpt2_vocab.items()
            }

        with open(merges_filepath, encoding="utf-8") as f:
            gpt2_merges = [tuple(line.rstrip().split(" ")) for line in f]
            merges = [
                (
                    bytes([gpt2_byte_decoder[token] for token in merge_token_1]),
                    bytes([gpt2_byte_decoder[token] for token in merge_token_2]),
                )
                for merge_token_1, merge_token_2 in gpt2_merges
            ]

        return cls(vocab, merges, special_tokens)


    def merge_pretoken(self, pretoken: str) -> list[int]:
        byte_objects = [bytes([id]) for id in pretoken.encode("utf-8")]
        for merged_pair in self.merges:
            if len(byte_objects) <= 1:
                break
            merged_bytes = merged_pair[0] + merged_pair[1]
            new_byte_objects = []
            i = 0
            while i < len(byte_objects):
                if i < len(byte_objects) - 1 and byte_objects[i] == merged_pair[0] and byte_objects[i + 1] == merged_pair[1]:
                    new_byte_objects.append(merged_bytes)
                    i += 2
                else:
                    new_byte_objects.append(byte_objects[i])
                    i += 1
            byte_objects = new_byte_objects
        token_ids = [self.bytes_to_token_id[byte_object] for byte_object in byte_objects]
        return token_ids
    

    def encode(
            self, 
            text: str,
        ) -> list[int]:
        chunks = self.splitter.split(text) if self.splitter else [text]
        token_ids = []
        for chunk in chunks:
            if len(chunk) == 0:
                continue
            if chunk in self.special_tokens_set:
                byte_object = chunk.encode("utf-8")
                token_ids.append(self.bytes_to_token_id[byte_object])
            else:
                for matched in PAT_RE.finditer(chunk):
                    group = matched.group()
                    new_token_ids = self.merge_pretoken(group)
                    token_ids.extend(new_token_ids)

        return token_ids
    

    def encode_iterable(
            self, 
            iterable: Iterable[str],
        ) -> Iterator[int]:
        for text in iterable:
            token_ids = self.encode(text)
            for token_id in token_ids:
                yield token_id


    def decode(
            self, 
            ids: list[int],
        ) -> str:
        byte_tokens = [self.vocab[id] for id in ids]
        byte_object = b"".join(byte_tokens)
        decoded_text = byte_object.decode("utf-8", errors="replace")
        return decoded_text
