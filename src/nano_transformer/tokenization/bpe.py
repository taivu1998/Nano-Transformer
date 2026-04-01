# from __future__ import annotations

# import os
# from typing import IO, Any, BinaryIO
# from collections.abc import Iterable
# from collections import Counter
# from jaxtyping import Float, Int
# import multiprocessing as mp

# import numpy.typing as npt
# import torch
# from torch import Tensor
# import regex as re
# import functools


# PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
# _FILE = None
# _SPLITTER = None

# def _init(input_path: str, splitter: re.Pattern):
#     global _FILE, _SPLITTER
#     _FILE = open(input_path, "rb")
#     _SPLITTER  = splitter 

# def special_splitter(special_tokens: list[str]) -> re.Pattern:
#     if not special_tokens:
#         return None
#     escaped = [re.escape(t) for t in special_tokens]
#     return re.compile("|".join(escaped))

# def find_chunk_boundaries(
#     file: BinaryIO,
#     desired_num_chunks: int,
#     split_special_token: bytes,
# ) -> list[int]:
#     """
#     Chunk the file into parts that can be counted independently.
#     May return fewer chunks if the boundaries end up overlapping.
#     """
#     assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

#     # Get total file size in bytes
#     file.seek(0, os.SEEK_END)
#     file_size = file.tell()
#     file.seek(0)

#     chunk_size = file_size // desired_num_chunks

#     # Initial guesses for chunk boundary locations, uniformly spaced
#     # Chunks start on previous index, don't include last index
#     chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
#     chunk_boundaries[-1] = file_size

#     mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

#     for bi in range(1, len(chunk_boundaries) - 1):
#         initial_position = chunk_boundaries[bi]
#         file.seek(initial_position)  # Start at boundary guess
#         while True:
#             mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

#             # If EOF, this boundary should be at the end of the file
#             if mini_chunk == b"":
#                 chunk_boundaries[bi] = file_size
#                 break

#             # Find the special token in the mini chunk
#             found_at = mini_chunk.find(split_special_token)
#             if found_at != -1:
#                 chunk_boundaries[bi] = initial_position + found_at
#                 break
#             initial_position += mini_chunk_size

#     # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
#     return sorted(set(chunk_boundaries))


# def pretokenize(boundary: tuple[int, int]) -> dict[tuple[bytes, ...], int]:
#     start, end = boundary
#     _FILE.seek(start)
#     input_text = _FILE.read(end - start).decode("utf-8", errors="ignore")
#     chunks = re.split(_SPLITTER, input_text)
#     chunk_pretoken_counts = dict()
        
#     for chunk in chunks:
#         for matched in re.finditer(PAT, chunk):
#             group = matched.group()
#             tokens = tuple([bytes([byte_id]) for byte_id in list(group.encode("utf-8"))])
#             chunk_pretoken_counts[tokens] = chunk_pretoken_counts.get(tokens, 0) + 1

#     return chunk_pretoken_counts


# def count_pair_frequencies(
#         pretoken_counts: dict[tuple[bytes, ...], int]
#     ) -> dict[tuple[bytes, bytes], int]:
#     pair_frequencies = dict()
#     for k, v in pretoken_counts.items():
#         for i in range(len(k) - 1):
#             pair = (k[i], k[i + 1])
#             pair_frequencies[pair] = pair_frequencies.get(pair, 0) + v
#     return pair_frequencies


# def update_pretokens(
#         pretoken_counts: dict[tuple[bytes, ...], int], 
#         pair_frequencies: dict[tuple[bytes, bytes], int], 
#         merged_pair: tuple[bytes, bytes]
#     ):
#     merged_bytes = merged_pair[0] + merged_pair[1]
#     pair_frequencies.pop(merged_pair)

#     freq_delta = Counter()
#     to_remove = []
#     new_pretoken_counts = dict()
#     for group, cnt in pretoken_counts.items():
#         new_group = None
#         i = 0
#         has_match = False
#         while i < len(group):
#             if i < len(group) - 1 and group[i] == merged_pair[0] and group[i + 1] == merged_pair[1]:
#                 has_match = True
#                 if new_group is None:
#                     new_group = []
#                     new_group.extend(group[:i])
#                 new_group.append(merged_bytes)
#                 if i >= 1:
#                     new_pair = (group[i - 1], merged_bytes)
#                     old_pair = (group[i - 1], merged_pair[0])
#                     freq_delta[new_pair] += cnt
#                     freq_delta[old_pair] -= cnt
#                 if i <= len(group) - 3:
#                     new_pair = (merged_bytes, group[i + 2])
#                     old_pair = (merged_pair[1], group[i + 2])
#                     freq_delta[new_pair] += cnt
#                     freq_delta[old_pair] -= cnt
#                 i += 2
#             else:
#                 if new_group is not None:
#                     new_group.append(group[i])
#                 i += 1
#         if has_match:
#             new_group = tuple(new_group)
#             new_pretoken_counts[new_group] = cnt
#             to_remove.append(group)
    
#     for group in to_remove:
#         pretoken_counts.pop(group)
#     pretoken_counts.update(new_pretoken_counts)

#     for pair, delta in freq_delta.items():
#         if delta:
#             pair_frequencies[pair] = pair_frequencies.get(pair, 0) + delta
#             if pair_frequencies[pair] == 0:
#                 pair_frequencies.pop(pair)
    

# def train_bpe(
#     input_path: str | os.PathLike,
#     vocab_size: int,
#     special_tokens: list[str],
#     **kwargs,
# ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
#     """Given the path to an input corpus, run train a BPE tokenizer and
#     output its vocabulary and merges.

#     Args:
#         input_path (str | os.PathLike): Path to BPE tokenizer training data.
#         vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
#         special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
#             These strings will never be split into multiple tokens, and will always be
#             kept as a single token. If these special tokens occur in the `input_path`,
#             they are treated as any other string.

#     Returns:
#         tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
#             vocab:
#                 The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
#                 to bytes (token bytes)
#             merges:
#                 BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
#                 representing that <token1> was merged with <token2>.
#                 Merges are ordered by order of creation.
#     """
#     # Initialize the vocabulary
#     vocab = {token_id : bytes([token_id]) for token_id in range(256)}
#     next_token_id = 256
#     for special_token in special_tokens:
#         vocab[next_token_id] = special_token.encode("utf-8")
#         next_token_id += 1
    
#     # Pre-tokenize
#     num_processes = 4
#     with open(input_path, 'rb') as f:
#         boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
#     boundary_list = zip(boundaries[:-1], boundaries[1:])
    
#     splitter = special_splitter(special_tokens)
#     with mp.Pool(processes=num_processes,
#                  initializer=_init,
#                  initargs=(input_path, splitter)) as pool:
#         chunk_pretoken_count_dicts = pool.map(pretokenize, boundary_list)
        
#     all_keys = set().union(*chunk_pretoken_count_dicts)
#     pretoken_counts = {k: sum(d.get(k, 0) for d in chunk_pretoken_count_dicts) for k in all_keys}

#     # Merge
#     num_iters = vocab_size - len(vocab)
#     merges = []
#     pair_frequencies = count_pair_frequencies(pretoken_counts)
#     for _ in range(num_iters):
#         merged_pair, _ = max(pair_frequencies.items(), key=lambda x: (x[1], x[0]))
#         merges.append(merged_pair)
#         vocab[next_token_id] = merged_pair[0] + merged_pair[1]
#         next_token_id += 1
#         update_pretokens(pretoken_counts, pair_frequencies, merged_pair)

#     return vocab, merges







from __future__ import annotations

import os
from typing import IO, Any, BinaryIO
from collections.abc import Iterable
from collections import Counter, defaultdict
from jaxtyping import Float, Int
import multiprocessing as mp
import regex as re


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_RE = re.compile(PAT)
_FILE = None
_SPLITTER = None


def _init(input_path: str, splitter: re.Pattern):
    global _FILE, _SPLITTER
    _FILE = open(input_path, "rb")
    _SPLITTER  = splitter 


def special_splitter(special_tokens: list[str]) -> re.Pattern:
    if not special_tokens:
        return None
    escaped = [re.escape(t) for t in sorted(special_tokens, key=lambda token: (-len(token), token))]
    return re.compile("|".join(escaped))


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes | Iterable[bytes],
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    if isinstance(split_special_token, bytes):
        split_special_tokens = (split_special_token,)
    else:
        split_special_tokens = tuple(token for token in split_special_token if token)

    if any(not isinstance(token, bytes) for token in split_special_tokens):
        raise TypeError("Special tokens must be represented as bytestrings.")

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    if not split_special_tokens:
        return [0, file_size]

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time
    max_token_len = max(len(token) for token in split_special_tokens)

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size + max_token_len - 1)  # Read ahead enough to catch straddling tokens.

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            found_positions = [mini_chunk.find(token) for token in split_special_tokens]
            found_positions = [position for position in found_positions if position != -1]
            if found_positions:
                chunk_boundaries[bi] = initial_position + min(found_positions)
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pretokenize(boundary: tuple[int, int]) -> dict[tuple[int, ...], int]:
    start, end = boundary
    _FILE.seek(start)
    input_text = _FILE.read(end - start).decode("utf-8", errors="ignore")
    chunks = _SPLITTER.split(input_text) if _SPLITTER else [input_text]
    chunk_pretoken_counts = Counter()
        
    for chunk in chunks:
        for matched in PAT_RE.finditer(chunk):
            group = matched.group()
            tokens = tuple(group.encode("utf-8"))
            chunk_pretoken_counts[tokens] += 1

    return chunk_pretoken_counts

##### Solution 1 #####
# def count_pair_frequencies(
#         pretoken_counts: dict[tuple[int, ...], int]
#     ) -> dict[tuple[int, int], int]:
#     pair_frequencies = Counter()
#     for k, v in pretoken_counts.items():
#         for i in range(len(k) - 1):
#             pair = (k[i], k[i + 1])
#             pair_frequencies[pair] += v
#     return pair_frequencies


# def update_pretokens(
#         pretoken_counts: dict[tuple[int, ...], int], 
#         pair_frequencies: dict[tuple[int, int], int], 
#         merged_pair: tuple[int, int],
#         merged_pair_id: int,
#     ):
#     pair_frequencies.pop(merged_pair, None)
#     freq_delta = Counter()
#     to_remove = []
#     new_pretoken_counts = Counter()

#     for group, cnt in pretoken_counts.items():
#         new_group = None
#         i = 0
#         has_match = False
#         while i < len(group):
#             if i < len(group) - 1 and group[i] == merged_pair[0] and group[i + 1] == merged_pair[1]:
#                 has_match = True
#                 if new_group is None:
#                     new_group = []
#                     new_group.extend(group[:i])
#                 new_group.append(merged_pair_id)
#                 if i >= 1:
#                     new_pair = (group[i - 1], merged_pair_id)
#                     old_pair = (group[i - 1], merged_pair[0])
#                     freq_delta[new_pair] += cnt
#                     freq_delta[old_pair] -= cnt
#                 if i <= len(group) - 3:
#                     new_pair = (merged_pair_id, group[i + 2])
#                     old_pair = (merged_pair[1], group[i + 2])
#                     freq_delta[new_pair] += cnt
#                     freq_delta[old_pair] -= cnt
#                 i += 2
#             else:
#                 if new_group is not None:
#                     new_group.append(group[i])
#                 i += 1
#         if has_match:
#             new_group = tuple(new_group)
#             new_pretoken_counts[new_group] += cnt
#             to_remove.append(group)
    
#     for group in to_remove:
#         pretoken_counts.pop(group)
#     pretoken_counts.update(new_pretoken_counts)

#     for pair, delta in freq_delta.items():
#         if delta:
#             pair_frequencies[pair] = pair_frequencies.get(pair, 0) + delta
#             if pair_frequencies[pair] == 0:
#                 pair_frequencies.pop(pair)
    

##### Solution 2 #####
def _pair_counts_of_seq(seq: tuple[int, ...]) -> Counter[tuple[int, int]]:
    c = Counter()
    n = len(seq)
    if n < 2:
        return c
    prev = seq[0]
    for i in range(1, n):
        cur = seq[i]
        c[(prev, cur)] += 1
        prev = cur
    return c


def _merge_group(
    group: tuple[int, ...],
    a: int,
    b: int,
    new_id: int,
) -> tuple[bool, tuple[int, ...]]:
    """Merge non-overlapping occurrences of (a,b) into new_id."""
    n = len(group)
    i = 0
    out: list[int] = []
    out_append = out.append
    changed = False
    while i < n:
        # Hoist len() and use i+1 < n to avoid millions of len() calls
        if i + 1 < n and group[i] == a and group[i + 1] == b:
            out_append(new_id)
            i += 2
            changed = True
        else:
            out_append(group[i])
            i += 1
    return changed, (tuple(out) if changed else group)


def build_pair_indexes(pretoken_counts: dict[tuple[int, ...], int]):
    pair_freq = Counter()
    pair_to_groups: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)

    for group, cnt in pretoken_counts.items():
        n = len(group)
        if n < 2:
            continue
        prev = group[0]
        for i in range(1, n):
            cur = group[i]
            p = (prev, cur)
            pair_freq[p] += cnt
            pair_to_groups[p].add(group)
            prev = cur
    return pair_freq, pair_to_groups


def update_pretokens_indexed(
    pretoken_counts: Dict[tuple[int, ...], int],
    pair_frequencies: Dict[tuple[int, int], int],
    pair_to_groups: Dict[tuple[int, int], set[tuple[int, ...]]],
    merged_pair: Tuple[int, int],
    merged_pair_id: int,
) -> None:
    a, b = merged_pair
    affected = pair_to_groups.pop(merged_pair, None)
    if not affected:
        return

    freq_delta = Counter()
    new_counts_accum = Counter()
    to_delete = []

    for group in list(affected):
        cnt = pretoken_counts.get(group)
        if not cnt:
            continue  # group already removed via collision in this loop

        changed, new_group = _merge_group(group, a, b, merged_pair_id)
        if not changed:
            continue

        to_delete.append(group)
        new_counts_accum[new_group] += cnt

        old_pairs = _pair_counts_of_seq(group)
        new_pairs = _pair_counts_of_seq(new_group)

        # Update inverted index membership
        for p in old_pairs:
            s = pair_to_groups.get(p)
            if s:
                s.discard(group)
                if not s:
                    pair_to_groups.pop(p, None)
        for p in new_pairs:
            pair_to_groups.setdefault(p, set()).add(new_group)

        # Frequency delta
        for p, c in old_pairs.items():
            freq_delta[p] -= c * cnt
        for p, c in new_pairs.items():
            freq_delta[p] += c * cnt

    # Apply counts and frequency
    for g in to_delete:
        pretoken_counts.pop(g, None)
    for g, add in new_counts_accum.items():
        pretoken_counts[g] = pretoken_counts.get(g, 0) + add
    for p, d in freq_delta.items():
        new_val = pair_frequencies.get(p, 0) + d
        if new_val:
            pair_frequencies[p] = new_val
        else:
            pair_frequencies.pop(p, None)


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    # Initialize the vocabulary
    vocab = {token_id : bytes([token_id]) for token_id in range(256)}
    next_token_id = 256
    for special_token in special_tokens:
        vocab[next_token_id] = special_token.encode("utf-8")
        next_token_id += 1
    
    # Pre-tokenize
    num_processes = min(4, (os.cpu_count() or 4))
    if os.path.getsize(input_path) < 32 * 1024 * 1024:  # <32MB
        num_processes = 1
    with open(input_path, 'rb') as f:
        boundaries = find_chunk_boundaries(
            f,
            num_processes,
            [special_token.encode("utf-8") for special_token in special_tokens],
        )
    boundary_list = zip(boundaries[:-1], boundaries[1:])
    splitter = special_splitter(special_tokens)

    if num_processes == 1:
        _init(input_path, splitter)
        chunk_pretoken_count_dicts = list(map(pretokenize, boundary_list))
    else:
        with mp.Pool(processes=num_processes,
                    initializer=_init,
                    initargs=(input_path, splitter)) as pool:
            chunk_pretoken_count_dicts = pool.map(pretokenize, boundary_list, chunksize=1)

    pretoken_counts = Counter()
    for d in chunk_pretoken_count_dicts:
        pretoken_counts.update(d)

    # Merge
    num_iters = vocab_size - len(vocab)
    merges = []
    # pair_frequencies = count_pair_frequencies(pretoken_counts)
    pair_frequencies, pair_to_groups = build_pair_indexes(pretoken_counts)

    for _ in range(num_iters):
        if not pair_frequencies:
            break
        merged_pair, _ = max(pair_frequencies.items(), key=lambda kv: (kv[1], vocab[kv[0][0]], vocab[kv[0][1]]))
        merges.append((vocab[merged_pair[0]], vocab[merged_pair[1]]))
        vocab[next_token_id] = vocab[merged_pair[0]] + vocab[merged_pair[1]]
        # update_pretokens(pretoken_counts, pair_frequencies, merged_pair, next_token_id)
        update_pretokens_indexed(
            pretoken_counts, pair_frequencies, pair_to_groups, merged_pair, next_token_id
        )
        next_token_id += 1
        
    return vocab, merges
