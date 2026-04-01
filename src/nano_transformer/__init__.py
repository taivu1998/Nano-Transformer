from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("nano-transformer")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "AdamW",
    "CosineAnnealingLR",
    "CrossEntropyLoss",
    "DataLoader",
    "DatasetSpec",
    "KVCache",
    "Muon",
    "MuonAdamW",
    "MoERoutingStats",
    "Embedding",
    "Linear",
    "MoESwiGLU",
    "MultiHeadSelfAttention",
    "RMSNorm",
    "RotaryPositionalEmbedding",
    "ScaledDotProductAttention",
    "Softmax",
    "SwiGLU",
    "TopKRouter",
    "Tokenizer",
    "Trainer",
    "TrainerConfig",
    "available_datasets",
    "TransformerBlock",
    "TransformerLM",
    "allocate_kv_caches",
    "branch_kv_caches",
    "clip_gradients",
    "decode_greedy",
    "decode_step",
    "decode_top_k",
    "decode_top_p",
    "find_chunk_boundaries",
    "generate",
    "gpt2_bytes_to_unicode",
    "get_dataset_spec",
    "initialize_kv_caches",
    "load_tokenized_dataset",
    "load_checkpoint",
    "create_optimizer",
    "prefill",
    "prepare_named_pretraining_data",
    "prepare_pretraining_data",
    "save_checkpoint",
    "sample_next_token",
    "split_muon_params",
    "tokenize_text_file",
    "train_bpe",
]

_EXPORTS = {
    "AdamW": ("nano_transformer.training", "AdamW"),
    "CosineAnnealingLR": ("nano_transformer.training", "CosineAnnealingLR"),
    "CrossEntropyLoss": ("nano_transformer.model", "CrossEntropyLoss"),
    "DataLoader": ("nano_transformer.training", "DataLoader"),
    "DatasetSpec": ("nano_transformer.training", "DatasetSpec"),
    "KVCache": ("nano_transformer.inference", "KVCache"),
    "Muon": ("nano_transformer.training", "Muon"),
    "MuonAdamW": ("nano_transformer.training", "MuonAdamW"),
    "MoERoutingStats": ("nano_transformer.moe", "MoERoutingStats"),
    "Embedding": ("nano_transformer.model", "Embedding"),
    "Linear": ("nano_transformer.model", "Linear"),
    "MoESwiGLU": ("nano_transformer.moe", "MoESwiGLU"),
    "MultiHeadSelfAttention": ("nano_transformer.model", "MultiHeadSelfAttention"),
    "RMSNorm": ("nano_transformer.model", "RMSNorm"),
    "RotaryPositionalEmbedding": ("nano_transformer.model", "RotaryPositionalEmbedding"),
    "ScaledDotProductAttention": ("nano_transformer.model", "ScaledDotProductAttention"),
    "Softmax": ("nano_transformer.model", "Softmax"),
    "SwiGLU": ("nano_transformer.model", "SwiGLU"),
    "TopKRouter": ("nano_transformer.moe", "TopKRouter"),
    "Tokenizer": ("nano_transformer.tokenization", "Tokenizer"),
    "Trainer": ("nano_transformer.training", "Trainer"),
    "TrainerConfig": ("nano_transformer.training", "TrainerConfig"),
    "available_datasets": ("nano_transformer.training", "available_datasets"),
    "TransformerBlock": ("nano_transformer.model", "TransformerBlock"),
    "TransformerLM": ("nano_transformer.model", "TransformerLM"),
    "allocate_kv_caches": ("nano_transformer.inference", "allocate_kv_caches"),
    "branch_kv_caches": ("nano_transformer.inference", "branch_kv_caches"),
    "clip_gradients": ("nano_transformer.training", "clip_gradients"),
    "decode_greedy": ("nano_transformer.inference", "decode_greedy"),
    "decode_step": ("nano_transformer.inference", "decode_step"),
    "decode_top_k": ("nano_transformer.inference", "decode_top_k"),
    "decode_top_p": ("nano_transformer.inference", "decode_top_p"),
    "find_chunk_boundaries": ("nano_transformer.tokenization", "find_chunk_boundaries"),
    "generate": ("nano_transformer.inference", "generate"),
    "gpt2_bytes_to_unicode": ("nano_transformer.tokenization", "gpt2_bytes_to_unicode"),
    "get_dataset_spec": ("nano_transformer.training", "get_dataset_spec"),
    "initialize_kv_caches": ("nano_transformer.inference", "initialize_kv_caches"),
    "load_tokenized_dataset": ("nano_transformer.training", "load_tokenized_dataset"),
    "load_checkpoint": ("nano_transformer.training", "load_checkpoint"),
    "create_optimizer": ("nano_transformer.training", "create_optimizer"),
    "prefill": ("nano_transformer.inference", "prefill"),
    "prepare_named_pretraining_data": ("nano_transformer.training", "prepare_named_pretraining_data"),
    "prepare_pretraining_data": ("nano_transformer.training", "prepare_pretraining_data"),
    "save_checkpoint": ("nano_transformer.training", "save_checkpoint"),
    "sample_next_token": ("nano_transformer.inference", "sample_next_token"),
    "split_muon_params": ("nano_transformer.training", "split_muon_params"),
    "tokenize_text_file": ("nano_transformer.training", "tokenize_text_file"),
    "train_bpe": ("nano_transformer.tokenization", "train_bpe"),
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
