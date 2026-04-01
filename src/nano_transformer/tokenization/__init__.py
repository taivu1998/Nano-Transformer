from importlib import import_module

__all__ = [
    "Tokenizer",
    "find_chunk_boundaries",
    "gpt2_bytes_to_unicode",
    "train_bpe",
]

_EXPORTS = {
    "Tokenizer": ("nano_transformer.tokenization.tokenizer", "Tokenizer"),
    "find_chunk_boundaries": ("nano_transformer.tokenization.bpe", "find_chunk_boundaries"),
    "gpt2_bytes_to_unicode": ("nano_transformer.tokenization.gpt2", "gpt2_bytes_to_unicode"),
    "train_bpe": ("nano_transformer.tokenization.bpe", "train_bpe"),
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
