from __future__ import annotations

from array import array
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..tokenization.tokenizer import Tokenizer

DEFAULT_SPECIAL_TOKENS = ("<|endoftext|>",)
TOKEN_CACHE_FORMAT_VERSION = 3


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    train_text_path: Path
    valid_text_path: Path
    vocab_path: Path
    merges_path: Path
    train_cache_path: Path
    valid_cache_path: Path
    special_tokens: tuple[str, ...] = DEFAULT_SPECIAL_TOKENS


def available_datasets() -> tuple[str, ...]:
    return ("tinystories", "openwebtext", "owt")


def get_dataset_spec(dataset_name: str, data_dir: str | Path = "data") -> DatasetSpec:
    data_dir = Path(data_dir)
    normalized_name = dataset_name.strip().lower()

    if normalized_name == "tinystories":
        return DatasetSpec(
            name="tinystories",
            train_text_path=data_dir / "TinyStoriesV2-GPT4-train.txt",
            valid_text_path=data_dir / "TinyStoriesV2-GPT4-valid.txt",
            vocab_path=data_dir / "train-bpe-tinystories-vocab.json",
            merges_path=data_dir / "train-bpe-tinystories-merges.txt",
            train_cache_path=data_dir / "tinystories-train-tokens.npy",
            valid_cache_path=data_dir / "tinystories-valid-tokens.npy",
        )

    if normalized_name in {"openwebtext", "owt"}:
        return DatasetSpec(
            name="openwebtext",
            train_text_path=data_dir / "owt_train.txt",
            valid_text_path=data_dir / "owt_valid.txt",
            vocab_path=data_dir / "train-bpe-openwebtext-vocab.json",
            merges_path=data_dir / "train-bpe-openwebtext-merges.txt",
            train_cache_path=data_dir / "owt-train-tokens.npy",
            valid_cache_path=data_dir / "owt-valid-tokens.npy",
        )

    raise ValueError(f"Unknown dataset {dataset_name!r}. Expected one of {available_datasets()}.")


def tokenize_text_file(
        text_path: str | Path,
        tokenizer: Tokenizer,
        output_path: str | Path,
        *,
        force_rebuild: bool = False,
        dtype: npt.DTypeLike | None = None,
        document_ids_output_path: str | Path | None = None,
        max_document_length: int | None = None,
    ) -> Path:
    text_path = Path(text_path)
    output_path = Path(output_path)
    document_ids_path = None if document_ids_output_path is None else Path(document_ids_output_path)
    if max_document_length is not None and max_document_length <= 0:
        raise ValueError(f"max_document_length must be positive when provided, got {max_document_length}.")

    document_eos_token_id = _resolve_document_eos_token_id(tokenizer)
    tokenizer_fingerprint = _tokenizer_fingerprint(tokenizer)
    metadata_path = _cache_metadata_path(output_path)
    if (
        output_path.exists()
        and not force_rebuild
        and (document_ids_path is None or document_ids_path.exists())
        and _cache_metadata_matches(
            _load_cache_metadata(metadata_path),
            max_document_length=max_document_length,
            document_eos_token_id=document_eos_token_id,
            tokenizer_fingerprint=tokenizer_fingerprint,
        )
    ):
        return output_path
    if not text_path.exists():
        raise FileNotFoundError(f"Could not find text dataset at {text_path}.")

    token_buffer = array("I")
    document_id_buffer = array("I") if document_ids_path is not None else None
    with text_path.open("r", encoding="utf-8") as f:
        for document_id, line in enumerate(f):
            token_ids = tokenizer.encode(line)
            if document_eos_token_id is not None:
                token_ids = [document_eos_token_id, *token_ids]
            if max_document_length is not None:
                token_ids = token_ids[:max_document_length]
            token_buffer.extend(token_ids)
            if document_id_buffer is not None and token_ids:
                document_id_buffer.extend([document_id] * len(token_ids))

    token_dtype = np.dtype(dtype or _select_token_dtype(len(tokenizer.vocab)))
    token_array = np.asarray(token_buffer, dtype=token_dtype)
    if token_array.ndim != 1 or token_array.size < 2:
        raise ValueError(f"Tokenized dataset {text_path} must contain at least two tokens, got {token_array.size}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, token_array)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(
            {
                "format_version": TOKEN_CACHE_FORMAT_VERSION,
                "max_document_length": max_document_length,
                "document_eos_token_id": document_eos_token_id,
                "tokenizer_fingerprint": tokenizer_fingerprint,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if document_ids_path is not None:
        document_ids_path.parent.mkdir(parents=True, exist_ok=True)
        document_ids_array = np.asarray(document_id_buffer, dtype=_select_document_dtype(len(document_id_buffer or [])))
        if document_ids_array.shape != token_array.shape:
            raise ValueError(
                "Document-id cache must align with the token cache, "
                f"got {document_ids_array.shape} document ids for token shape {token_array.shape}."
            )
        np.save(document_ids_path, document_ids_array)
    return output_path


def load_tokenized_dataset(
        token_path: str | Path,
        mmap_mode: str | None = "r",
    ) -> npt.NDArray[np.integer] | np.memmap:
    token_path = Path(token_path)
    if not token_path.exists():
        raise FileNotFoundError(f"Could not find token cache at {token_path}.")

    token_ids = np.load(token_path, mmap_mode=mmap_mode)
    if token_ids.ndim != 1:
        raise ValueError(f"Token cache {token_path} must be 1D, got shape {token_ids.shape}.")
    if token_ids.size < 2:
        raise ValueError(f"Token cache {token_path} must contain at least two tokens, got {token_ids.size}.")
    return token_ids


def load_document_ids(
        document_ids_path: str | Path,
        mmap_mode: str | None = "r",
    ) -> npt.NDArray[np.integer] | np.memmap:
    document_ids_path = Path(document_ids_path)
    if not document_ids_path.exists():
        raise FileNotFoundError(f"Could not find document-id cache at {document_ids_path}.")

    document_ids = np.load(document_ids_path, mmap_mode=mmap_mode)
    if document_ids.ndim != 1:
        raise ValueError(f"Document-id cache {document_ids_path} must be 1D, got shape {document_ids.shape}.")
    return document_ids


def default_document_ids_path(token_cache_path: str | Path) -> Path:
    token_cache_path = Path(token_cache_path)
    return token_cache_path.with_name(f"{token_cache_path.stem}-doc-ids.npy")


def prepare_pretraining_data(
        *,
        train_text_path: str | Path,
        valid_text_path: str | Path,
        vocab_path: str | Path,
        merges_path: str | Path,
        train_cache_path: str | Path,
        valid_cache_path: str | Path,
        special_tokens: list[str] | tuple[str, ...] | None = None,
        force_rebuild: bool = False,
        mmap_mode: str | None = "r",
        train_document_ids_path: str | Path | None = None,
        valid_document_ids_path: str | Path | None = None,
        return_document_ids: bool = False,
        max_document_length: int | None = None,
    ) -> tuple[npt.NDArray[np.integer] | np.memmap, npt.NDArray[np.integer] | np.memmap, Tokenizer] | tuple[
        npt.NDArray[np.integer] | np.memmap,
        npt.NDArray[np.integer] | np.memmap,
        Tokenizer,
        npt.NDArray[np.integer] | np.memmap,
        npt.NDArray[np.integer] | np.memmap,
    ]:
    tokenizer = Tokenizer.from_files(
        vocab_filepath=vocab_path,
        merges_filepath=merges_path,
        special_tokens=list(special_tokens or DEFAULT_SPECIAL_TOKENS),
    )

    resolved_train_document_ids_path = (
        Path(train_document_ids_path) if train_document_ids_path is not None else default_document_ids_path(train_cache_path)
    )
    resolved_valid_document_ids_path = (
        Path(valid_document_ids_path) if valid_document_ids_path is not None else default_document_ids_path(valid_cache_path)
    )
    token_dtype = _select_token_dtype(len(tokenizer.vocab))
    train_cache_path = tokenize_text_file(
        train_text_path,
        tokenizer,
        train_cache_path,
        force_rebuild=force_rebuild,
        dtype=token_dtype,
        document_ids_output_path=resolved_train_document_ids_path if return_document_ids else None,
        max_document_length=max_document_length,
    )
    valid_cache_path = tokenize_text_file(
        valid_text_path,
        tokenizer,
        valid_cache_path,
        force_rebuild=force_rebuild,
        dtype=token_dtype,
        document_ids_output_path=resolved_valid_document_ids_path if return_document_ids else None,
        max_document_length=max_document_length,
    )

    train_dataset = load_tokenized_dataset(train_cache_path, mmap_mode=mmap_mode)
    valid_dataset = load_tokenized_dataset(valid_cache_path, mmap_mode=mmap_mode)
    if not return_document_ids:
        return train_dataset, valid_dataset, tokenizer

    train_document_ids = load_document_ids(resolved_train_document_ids_path, mmap_mode=mmap_mode)
    valid_document_ids = load_document_ids(resolved_valid_document_ids_path, mmap_mode=mmap_mode)
    if len(train_document_ids) != len(train_dataset):
        raise ValueError("Train document ids must align with the train token cache.")
    if len(valid_document_ids) != len(valid_dataset):
        raise ValueError("Validation document ids must align with the validation token cache.")
    return train_dataset, valid_dataset, tokenizer, train_document_ids, valid_document_ids


def prepare_named_pretraining_data(
        dataset_name: str,
        *,
        data_dir: str | Path = "data",
        force_rebuild: bool = False,
        mmap_mode: str | None = "r",
        max_document_length: int | None = None,
    ) -> tuple[npt.NDArray[np.integer] | np.memmap, npt.NDArray[np.integer] | np.memmap, Tokenizer, DatasetSpec]:
    spec = get_dataset_spec(dataset_name, data_dir=data_dir)
    train_dataset, valid_dataset, tokenizer = prepare_pretraining_data(
        train_text_path=spec.train_text_path,
        valid_text_path=spec.valid_text_path,
        vocab_path=spec.vocab_path,
        merges_path=spec.merges_path,
        train_cache_path=spec.train_cache_path,
        valid_cache_path=spec.valid_cache_path,
        special_tokens=spec.special_tokens,
        force_rebuild=force_rebuild,
        mmap_mode=mmap_mode,
        max_document_length=max_document_length,
    )
    return train_dataset, valid_dataset, tokenizer, spec


class DataLoader:
    def __init__(
        self,
        dataset: npt.NDArray[np.integer] | np.memmap,
        batch_size: int,
        context_length: int,
        device: str | torch.device,
        *,
        document_ids: npt.NDArray[np.integer] | np.memmap | None = None,
        rng: np.random.Generator | None = None,
        pin_memory: bool | None = None,
        document_boundary_sampling_probability: float = 0.0,
        target_horizon: int = 1,
    ):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if context_length <= 0:
            raise ValueError(f"context_length must be positive, got {context_length}.")
        if target_horizon <= 0:
            raise ValueError(f"target_horizon must be positive, got {target_horizon}.")
        if len(dataset) < context_length + target_horizon:
            raise ValueError(
                "dataset must contain at least context_length + target_horizon tokens, "
                f"got len(dataset)={len(dataset)}, context_length={context_length}, "
                f"target_horizon={target_horizon}."
            )

        self.dataset = dataset
        self.document_ids = document_ids
        self.batch_size = batch_size
        self.context_length = context_length
        self.target_horizon = target_horizon
        self.device = torch.device(device)
        self.rng = rng
        self.pin_memory = self.device.type == "cuda" if pin_memory is None else pin_memory
        if not 0.0 <= document_boundary_sampling_probability <= 1.0:
            raise ValueError(
                "document_boundary_sampling_probability must be in [0, 1], "
                f"got {document_boundary_sampling_probability}."
            )
        self.document_boundary_sampling_probability = document_boundary_sampling_probability
        if self.document_ids is not None and len(self.document_ids) != len(self.dataset):
            raise ValueError(
                f"document_ids must align with dataset length, got len(document_ids)={len(self.document_ids)} "
                f"and len(dataset)={len(self.dataset)}."
            )
        self._update_sampling_bounds()

    def set_batch_size(self, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self.batch_size = batch_size

    def set_context_length(self, context_length: int) -> None:
        if context_length <= 0:
            raise ValueError(f"context_length must be positive, got {context_length}.")
        if len(self.dataset) < context_length + self.target_horizon:
            raise ValueError(
                "dataset must contain at least context_length + target_horizon tokens, "
                f"got len(dataset)={len(self.dataset)}, context_length={context_length}, "
                f"target_horizon={self.target_horizon}."
            )
        self.context_length = context_length
        self._update_sampling_bounds()

    def set_target_horizon(self, target_horizon: int) -> None:
        if target_horizon <= 0:
            raise ValueError(f"target_horizon must be positive, got {target_horizon}.")
        if len(self.dataset) < self.context_length + target_horizon:
            raise ValueError(
                "dataset must contain at least context_length + target_horizon tokens, "
                f"got len(dataset)={len(self.dataset)}, context_length={self.context_length}, "
                f"target_horizon={target_horizon}."
            )
        self.target_horizon = target_horizon
        self._update_sampling_bounds()

    def get_batch(
        self,
        *,
        return_document_ids: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        start_indices = self._sample_start_indices()
        indices = start_indices[:, np.newaxis] + np.arange(self.context_length + self.target_horizon)
        batch = np.asarray(self.dataset[indices], dtype=np.int64)
        x_cpu = torch.from_numpy(batch[:, : self.context_length])
        y_cpu = torch.from_numpy(self._stack_future_targets(batch))
        if self.pin_memory:
            x_cpu = x_cpu.pin_memory()
            y_cpu = y_cpu.pin_memory()
        x = x_cpu.to(self.device, dtype=torch.long, non_blocking=self.pin_memory)
        y = y_cpu.to(self.device, dtype=torch.long, non_blocking=self.pin_memory)
        if not return_document_ids:
            return x, y

        if self.document_ids is None:
            return x, y, None, None

        batch_document_ids = np.asarray(self.document_ids[indices], dtype=np.int64)
        doc_x_cpu = torch.from_numpy(batch_document_ids[:, : self.context_length])
        doc_y_cpu = torch.from_numpy(self._stack_future_targets(batch_document_ids))
        if self.target_horizon == 1:
            loss_mask_cpu = doc_x_cpu == doc_y_cpu
        else:
            loss_mask_cpu = doc_x_cpu.unsqueeze(-1) == doc_y_cpu
        if self.pin_memory:
            doc_x_cpu = doc_x_cpu.pin_memory()
            loss_mask_cpu = loss_mask_cpu.pin_memory()
        doc_x = doc_x_cpu.to(self.device, dtype=torch.long, non_blocking=self.pin_memory)
        loss_mask = loss_mask_cpu.to(self.device, dtype=torch.bool, non_blocking=self.pin_memory)
        return x, y, doc_x, loss_mask

    def _randint(self, low: int, high: int, size: int) -> npt.NDArray[np.int64]:
        if self.rng is None:
            return np.random.randint(low=low, high=high, size=size)
        return self.rng.integers(low=low, high=high, size=size)

    def _random(self, size: int) -> npt.NDArray[np.float64]:
        if self.rng is None:
            return np.random.random(size)
        return self.rng.random(size)

    def _sample_start_indices(self) -> npt.NDArray[np.int64]:
        start_indices = self._randint(low=0, high=self.max_start_index, size=self.batch_size)
        if (
            self.document_ids is None
            or self.document_boundary_sampling_probability == 0.0
            or self.document_start_indices.size == 0
        ):
            return start_indices

        use_boundary = self._random(self.batch_size) < self.document_boundary_sampling_probability
        num_boundary = int(use_boundary.sum())
        if num_boundary == 0:
            return start_indices

        sampled_boundary_offsets = self._randint(low=0, high=len(self.document_start_indices), size=num_boundary)
        start_indices[use_boundary] = self.document_start_indices[sampled_boundary_offsets]
        return start_indices

    def _update_sampling_bounds(self) -> None:
        self.max_start_index = len(self.dataset) - self.context_length - self.target_horizon + 1
        self.document_start_indices = np.empty(0, dtype=np.int64)
        if self.document_ids is None:
            return
        document_start_mask = np.empty(len(self.document_ids), dtype=bool)
        document_start_mask[0] = True
        if len(self.document_ids) > 1:
            document_start_mask[1:] = self.document_ids[1:] != self.document_ids[:-1]
        valid_start_mask = np.zeros(len(self.document_ids), dtype=bool)
        valid_start_mask[: self.max_start_index] = True
        self.document_start_indices = np.flatnonzero(document_start_mask & valid_start_mask).astype(np.int64, copy=False)

    def _stack_future_targets(self, values: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        if self.target_horizon == 1:
            return values[:, 1 : self.context_length + 1]
        future_targets = [
            values[:, offset : offset + self.context_length]
            for offset in range(1, self.target_horizon + 1)
        ]
        return np.stack(future_targets, axis=-1)


def _cache_metadata_path(output_path: str | Path) -> Path:
    output_path = Path(output_path)
    return output_path.with_name(f"{output_path.stem}-meta.json")


def _resolve_document_eos_token_id(tokenizer: Tokenizer) -> int | None:
    if not tokenizer.special_tokens:
        return None
    eos_token = tokenizer.special_tokens[0].encode("utf-8")
    return tokenizer.bytes_to_token_id.get(eos_token)


def _load_cache_metadata(metadata_path: Path) -> dict[str, Any] | None:
    if not metadata_path.exists():
        return None
    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _cache_metadata_matches(
    metadata: dict[str, Any] | None,
    *,
    max_document_length: int | None,
    document_eos_token_id: int | None,
    tokenizer_fingerprint: str,
) -> bool:
    if metadata is None:
        return False
    return (
        metadata.get("format_version") == TOKEN_CACHE_FORMAT_VERSION
        and metadata.get("max_document_length") == max_document_length
        and metadata.get("document_eos_token_id") == document_eos_token_id
        and metadata.get("tokenizer_fingerprint") == tokenizer_fingerprint
    )


def _tokenizer_fingerprint(tokenizer: Tokenizer) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"nano_transformer_tokenizer_v1")
    for special_token in tokenizer.special_tokens:
        encoded = special_token.encode("utf-8")
        hasher.update(len(encoded).to_bytes(4, "little"))
        hasher.update(encoded)
    for token_id in sorted(tokenizer.vocab):
        token_bytes = tokenizer.vocab[token_id]
        hasher.update(int(token_id).to_bytes(4, "little", signed=False))
        hasher.update(len(token_bytes).to_bytes(4, "little"))
        hasher.update(token_bytes)
    for left, right in tokenizer.merges:
        hasher.update(len(left).to_bytes(4, "little"))
        hasher.update(left)
        hasher.update(len(right).to_bytes(4, "little"))
        hasher.update(right)
    return hasher.hexdigest()


def _select_token_dtype(vocab_size: int) -> np.dtype:
    max_token_id = max(vocab_size - 1, 0)
    if max_token_id <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    return np.dtype(np.int32)


def _select_document_dtype(num_documents: int) -> np.dtype:
    max_document_id = max(num_documents - 1, 0)
    if max_document_id <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    return np.dtype(np.int32)


__all__ = [
    "DEFAULT_SPECIAL_TOKENS",
    "DataLoader",
    "DatasetSpec",
    "available_datasets",
    "default_document_ids_path",
    "get_dataset_spec",
    "load_document_ids",
    "load_tokenized_dataset",
    "prepare_named_pretraining_data",
    "prepare_pretraining_data",
    "tokenize_text_file",
]
