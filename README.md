# Nano-Transformer

`nano-transformer` is a from-scratch language-model codebase that grows from core Transformer building blocks into a small but serious pretraining stack.

It includes:

- GPT-style Transformer components implemented directly in PyTorch
- GPT-2 style BPE tokenization and tokenizer training utilities
- modern attention features such as merged QKV, GQA, RoPE, QK-Norm, softcapping, and optional sliding-window attention
- inference utilities with preallocated KV cache and multiple decoding strategies
- Mixture-of-Experts support with shared experts, capacity control, routing losses, and distributed routing-stat synchronization
- a configurable pretraining loop with stage-based schedules, document-aware batching, optional Muon, checkpointing, and evaluation

The implementation lives in [`src/nano_transformer/`](./src/nano_transformer), runnable entrypoints live in [`scripts/`](./scripts), and the test suite lives in [`tests/`](./tests).

## Status

The current codebase covers the full path from tokenizer training to pretraining, checkpointing, evaluation, and text generation.

Current validation in this repository:

- `uv run pytest` -> `117 passed, 2 skipped`
- script-level pretrain / eval / sample flows are covered by tests in [`tests/test_scripts.py`](./tests/test_scripts.py)

The two skipped tests are memory-usage checks that depend on local resource limits.

## Highlights

### Model architecture

- `TransformerLM` with:
  - merged QKV projection
  - grouped-query attention (`num_kv_heads`)
  - RoPE with optional scaling (`linear` or `yarn`)
  - QK-Norm
  - attention-logit and final-logit softcapping
  - zero-init residual branch outputs
  - optional tied embeddings
  - optional multi-token prediction heads
  - optional local sliding-window attention with configurable global prefix tokens

### Inference

- preallocated KV cache for efficient autoregressive decoding
- `prefill`, `decode_step`, cache branching, and a high-level `generate(...)`
- decoding strategies:
  - greedy
  - multinomial sampling
  - top-k
  - top-p

### MoE

- vectorized top-k token-choice routing
- optional shared experts
- capacity limiting with dropped-token accounting
- auxiliary load-balancing loss
- router z-loss
- optional bias-based balancing
- globally synchronized routing stats under distributed training

### Data and training

- GPT-2-compatible tokenizer loader
- BPE training utilities
- cached tokenized datasets with tokenizer fingerprinting
- document-EoS-prefixed tokenization
- document-aware batch starts and loss masking
- max-document-length truncation
- stage-based schedules for:
  - batch size
  - context length
  - attention window
  - MTP horizon / weights
- AdamW and Muon optimizer paths
- LR scaling with effective batch size
- LR-tied weight decay scheduling
- cautious weight decay option
- gradient accumulation
- TF32, autocast, and optional `torch.compile`
- checkpoint save/load with resume support

## Repository Layout

```text
src/nano_transformer/
  __init__.py
  model.py
  moe.py
  inference/
    decoding.py
    kv_cache.py
  tokenization/
    tokenizer.py
    bpe.py
    gpt2.py
  training/
    data.py
    optim.py
    trainer.py
    checkpointing.py

scripts/
  pretrain.py
  sample.py
  eval.py
  train_bpe.py

tests/
  test_model.py
  test_inference.py
  test_moe.py
  test_optimizer.py
  test_trainer.py
  test_scripts.py
  ...
```

## Setup

This repository is configured as a [`uv`](https://docs.astral.sh/uv/) project.

### Recommended setup

```sh
brew install uv
uv sync
```

If you do not want to sync up front, `uv run ...` will also resolve and run commands in the project environment automatically.

### Python version

- Python `>= 3.11`

### Run the full test suite

```sh
uv run pytest
```

## Data

The repository already includes:

- TinyStories train/valid text
- OpenWebText sample train/valid text
- pre-trained tokenizer artifacts for both datasets

Default dataset names accepted by [`scripts/pretrain.py`](./scripts/pretrain.py):

- `tinystories`
- `openwebtext`
- `owt`

If you want to refresh the raw text files manually:

```sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz
```

## Quick Start

### 1. Run the tests

```sh
uv run pytest
```

### 2. Pretrain a small dense model

```sh
uv run scripts/pretrain.py \
  --dataset tinystories \
  --context-length 128 \
  --d-model 256 \
  --num-layers 4 \
  --num-heads 8 \
  --batch-size 16 \
  --gradient-accumulation-steps 4 \
  --max-iters 1000 \
  --device cpu
```

Outputs are written under:

```text
out/pretrain/<dataset_name>/
```

This directory contains:

- `latest.pt`
- `best.pt`
- `run_config.json`
- `trainer_config.json`
- `metrics.jsonl`

### 3. Sample from a checkpoint

```sh
uv run scripts/sample.py \
  --run-dir out/pretrain/tinystories \
  --prompt "Once upon a time" \
  --max-new-tokens 64 \
  --strategy top_k \
  --top-k 40
```

### 4. Evaluate a checkpoint

```sh
uv run scripts/eval.py \
  --run-dir out/pretrain/tinystories \
  --eval-iters 20
```

The eval script reports:

- train/valid total loss
- train/valid CE loss
- MoE auxiliary and z-loss terms
- `valid_bits_per_byte`

`valid_bits_per_byte` is computed from CE loss against the raw validation text units actually evaluated, not from auxiliary losses or synthetic document-EoS cache tokens.

## Training the Tokenizer

There are two ways to work with tokenizer training.

### Use the library API

This is the most flexible route:

```python
from nano_transformer import train_bpe

vocab, merges = train_bpe(
    input_path="data/TinyStoriesV2-GPT4-train.txt",
    vocab_size=10000,
    special_tokens=["<|endoftext|>"],
)
```

### Use the helper script

[`scripts/train_bpe.py`](./scripts/train_bpe.py) contains small helper functions for serializing tokenizer artifacts for the bundled datasets. It is currently a minimal helper script rather than a full argparse CLI, and running it as-is invokes the OpenWebText helper path defined at the bottom of the file.

Run it with the project environment:

```sh
uv run scripts/train_bpe.py
```

If you want custom tokenizer-training behavior, prefer calling the library API or editing the helper functions in [`scripts/train_bpe.py`](./scripts/train_bpe.py).

## Pretraining Guide

[`scripts/pretrain.py`](./scripts/pretrain.py) is the main training entrypoint.

### Default baseline

The default model is intentionally modest:

- `context_length=128`
- `d_model=256`
- `num_layers=4`
- `num_heads=8`
- `batch_size=16`
- `optimizer=adamw`
- `tie_embeddings=True`
- `scale_embeddings=True`
- `use_qk_norm=True`
- `zero_init_residual=True`

### Common dense run

```sh
uv run scripts/pretrain.py \
  --dataset tinystories \
  --context-length 256 \
  --d-model 384 \
  --num-layers 6 \
  --num-heads 8 \
  --batch-size 8 \
  --gradient-accumulation-steps 8 \
  --max-iters 5000 \
  --learning-rate 3e-4 \
  --device cuda
```

### Long-context staged run

You can stage context length, batch size, attention window, and MTP horizon over training.

```sh
uv run scripts/pretrain.py \
  --dataset tinystories \
  --context-length 256 \
  --context-stage 1000:512 \
  --context-stage 3000:1024 \
  --training-stage start=1000,window=256 \
  --training-stage start=3000,window=full \
  --batch-size 16 \
  --batch-size-stage 3000:8 \
  --max-iters 5000 \
  --rope-scaling-type yarn \
  --rope-scaling-factor 4.0
```

Notes:

- `window=<int>` enables sliding-window attention.
- `window=full` explicitly restores full attention.
- `--training-stage` can also change batch size, context length, and MTP weights.

### MoE run

```sh
uv run scripts/pretrain.py \
  --dataset tinystories \
  --num-experts 8 \
  --num-experts-per-token 2 \
  --num-shared-experts 1 \
  --moe-layers all \
  --moe-capacity-factor 1.25 \
  --moe-aux-loss-coef 0.01 \
  --moe-z-loss-coef 0.001 \
  --moe-router-balance-strategy aux_loss
```

### Muon run

```sh
uv run scripts/pretrain.py \
  --dataset tinystories \
  --optimizer muon \
  --cautious-weight-decay \
  --muon-momentum 0.95 \
  --muon-ns-steps 5
```

### Distributed run

The training script supports DDP. A simple example:

```sh
python3 -m torch.distributed.run \
  --nproc_per_node 2 \
  scripts/pretrain.py \
  --dataset tinystories \
  --device cuda
```

On non-CUDA distributed environments, the script falls back to CPU rather than trying unsupported device backends.

## Sampling Guide

[`scripts/sample.py`](./scripts/sample.py) supports:

- greedy decoding
- multinomial sampling
- top-k
- top-p
- cache-backed generation
- batched multi-sample generation

Examples:

### Greedy

```sh
uv run scripts/sample.py \
  --run-dir out/pretrain/tinystories \
  --prompt "The dragon" \
  --strategy greedy
```

### Top-k sampling

```sh
uv run scripts/sample.py \
  --run-dir out/pretrain/tinystories \
  --prompt "The dragon" \
  --strategy top_k \
  --top-k 50 \
  --temperature 0.8 \
  --max-new-tokens 128
```

### Top-p sampling without KV cache

```sh
uv run scripts/sample.py \
  --run-dir out/pretrain/tinystories \
  --prompt "The dragon" \
  --strategy top_p \
  --top-p 0.9 \
  --num-samples 4 \
  --no-kv-cache
```

Empty prompts are supported if the tokenizer has a special token that can be used as a BOS seed.

## Python API Examples

### Load a tokenizer and encode text

```python
from nano_transformer import Tokenizer

tokenizer = Tokenizer.from_files(
    vocab_filepath="data/train-bpe-tinystories-vocab.json",
    merges_filepath="data/train-bpe-tinystories-merges.txt",
    special_tokens=["<|endoftext|>"],
)

token_ids = tokenizer.encode("hello world")
text = tokenizer.decode(token_ids)
```

### Build a model and generate text

```python
import torch
from nano_transformer import TransformerLM, generate

model = TransformerLM(
    vocab_size=50257,
    context_length=128,
    d_model=256,
    num_layers=4,
    num_heads=8,
    d_ff=1024,
    rope_theta=10000.0,
)

prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
output = generate(model, prompt, max_new_tokens=16, strategy="greedy")
```

### Use the KV-cache helpers directly

```python
from nano_transformer import allocate_kv_caches, prefill, decode_step

kv_caches = allocate_kv_caches(model, batch_size=1, total_seq_len=64)
logits, kv_caches = prefill(model, prompt, kv_caches=kv_caches)
logits, kv_caches = decode_step(model, output[:, -1:], kv_caches)
```

### Prepare data and build a trainer

```python
from pathlib import Path

from nano_transformer import TransformerLM
from nano_transformer.training import Trainer, TrainerConfig, prepare_pretraining_data

train_dataset, valid_dataset, tokenizer = prepare_pretraining_data(
    train_text_path=Path("data/TinyStoriesV2-GPT4-train.txt"),
    valid_text_path=Path("data/TinyStoriesV2-GPT4-valid.txt"),
    vocab_path=Path("data/train-bpe-tinystories-vocab.json"),
    merges_path=Path("data/train-bpe-tinystories-merges.txt"),
    train_cache_path=Path("data/tinystories-train-tokens.npy"),
    valid_cache_path=Path("data/tinystories-valid-tokens.npy"),
)

model = TransformerLM(
    vocab_size=len(tokenizer.vocab),
    context_length=128,
    d_model=256,
    num_layers=4,
    num_heads=8,
    d_ff=1024,
    rope_theta=10000.0,
)

config = TrainerConfig(
    batch_size=16,
    context_length=128,
    max_iters=1000,
    device="cpu",
    output_dir="out/example",
)

trainer = Trainer(model, train_dataset, valid_dataset, config)
trainer.train()
```

## Implementation Notes

### Attention stack

The attention implementation in [`src/nano_transformer/model.py`](./src/nano_transformer/model.py) includes:

- merged QKV projection for fewer projection ops
- grouped-query attention to reduce KV cost
- RoPE with runtime position support and cache-safe application
- optional QK-Norm
- SDPA fast path when available, with explicit fallback
- optional local sliding-window attention
- optional global prefix tokens inside the local attention mask

### Inference path

The inference package in [`src/nano_transformer/inference/`](./src/nano_transformer/inference) uses preallocated KV caches rather than repeated concatenation during normal generation. It supports:

- prefill once, decode incrementally
- cache branching for multi-sample decoding
- safe validation of cache batch size and cache length

### MoE path

The MoE implementation in [`src/nano_transformer/moe.py`](./src/nano_transformer/moe.py) is fully vectorized in the model forward path.

It includes:

- top-k expert routing
- normalized routing weights
- shared experts
- capacity-based dropping
- routed-token accounting
- synchronized expert-load / importance stats under DDP

### Data pipeline

The data pipeline in [`src/nano_transformer/training/data.py`](./src/nano_transformer/training/data.py) does more than simple contiguous token slicing.

It supports:

- cached tokenized datasets
- cache invalidation when tokenizer configuration changes
- document-id caches
- document-EoS-prefixed examples
- document-boundary-aware batch starts
- loss masking for cross-document targets
- max-document-length truncation

## Public API Surface

The package root re-exports the most useful entry points lazily from [`src/nano_transformer/__init__.py`](./src/nano_transformer/__init__.py), including:

- model pieces: `TransformerLM`, `TransformerBlock`, `MultiHeadSelfAttention`, `SwiGLU`, `RMSNorm`
- inference: `generate`, `prefill`, `decode_step`, `KVCache`
- tokenization: `Tokenizer`, `train_bpe`
- training: `Trainer`, `TrainerConfig`, `prepare_pretraining_data`, `create_optimizer`
- optimizers: `AdamW`, `Muon`, `MuonAdamW`

## Development Notes

### Run targeted tests

```sh
uv run pytest tests/test_model.py
uv run pytest tests/test_inference.py
uv run pytest tests/test_moe.py
uv run pytest tests/test_trainer.py
```

### Useful files to start from

- model core: [`src/nano_transformer/model.py`](./src/nano_transformer/model.py)
- MoE: [`src/nano_transformer/moe.py`](./src/nano_transformer/moe.py)
- data pipeline: [`src/nano_transformer/training/data.py`](./src/nano_transformer/training/data.py)
- trainer: [`src/nano_transformer/training/trainer.py`](./src/nano_transformer/training/trainer.py)
- optimizer stack: [`src/nano_transformer/training/optim.py`](./src/nano_transformer/training/optim.py)
- decoding + KV cache: [`src/nano_transformer/inference/decoding.py`](./src/nano_transformer/inference/decoding.py), [`src/nano_transformer/inference/kv_cache.py`](./src/nano_transformer/inference/kv_cache.py)

## Philosophy

This repository aims to sit in a useful middle ground:

- lower-level and more educational than a production LLM framework
- much more complete than a single-file toy GPT
- explicit enough that architecture and systems decisions are easy to inspect, test, and extend

If you want a compact research codebase that still supports modern attention variants, MoE, caching, and pretraining workflows, this repo is built for that use case.
