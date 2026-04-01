import json
from pathlib import Path

import numpy as np
import pytest

from nano_transformer import TransformerLM
import torch

from nano_transformer.training import (
    DataLoader,
    Trainer,
    TrainerConfig,
    TrainingSchedule,
    TrainingStage,
    default_document_ids_path,
    prepare_pretraining_data,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_prepare_pretraining_data_creates_token_caches(tmp_path):
    train_text = tmp_path / "train.txt"
    valid_text = tmp_path / "valid.txt"
    train_text.write_text("hello world\nhello transformer\n", encoding="utf-8")
    valid_text.write_text("validation text\n", encoding="utf-8")

    train_cache = tmp_path / "train-tokens.npy"
    valid_cache = tmp_path / "valid-tokens.npy"
    train_dataset, valid_dataset, tokenizer = prepare_pretraining_data(
        train_text_path=train_text,
        valid_text_path=valid_text,
        vocab_path=FIXTURES / "gpt2_vocab.json",
        merges_path=FIXTURES / "gpt2_merges.txt",
        train_cache_path=train_cache,
        valid_cache_path=valid_cache,
    )

    assert train_cache.exists()
    assert valid_cache.exists()
    assert train_dataset.ndim == 1
    assert valid_dataset.ndim == 1
    assert len(train_dataset) > 2
    assert len(valid_dataset) > 2
    assert len(tokenizer.vocab) > 0


def test_prepare_pretraining_data_can_return_document_ids(tmp_path):
    train_text = tmp_path / "train.txt"
    valid_text = tmp_path / "valid.txt"
    train_text.write_text("hello world\nsecond document\n", encoding="utf-8")
    valid_text.write_text("validation one\nvalidation two\n", encoding="utf-8")

    train_cache = tmp_path / "train-tokens.npy"
    valid_cache = tmp_path / "valid-tokens.npy"
    train_doc_ids_path = default_document_ids_path(train_cache)
    valid_doc_ids_path = default_document_ids_path(valid_cache)

    train_dataset, valid_dataset, tokenizer, train_document_ids, valid_document_ids = prepare_pretraining_data(
        train_text_path=train_text,
        valid_text_path=valid_text,
        vocab_path=FIXTURES / "gpt2_vocab.json",
        merges_path=FIXTURES / "gpt2_merges.txt",
        train_cache_path=train_cache,
        valid_cache_path=valid_cache,
        return_document_ids=True,
    )

    assert train_doc_ids_path.exists()
    assert valid_doc_ids_path.exists()
    assert len(train_document_ids) == len(train_dataset)
    assert len(valid_document_ids) == len(valid_dataset)
    assert train_document_ids[0] == 0
    assert train_document_ids.max() == 1
    assert valid_document_ids[0] == 0
    assert valid_document_ids.max() == 1
    assert len(tokenizer.vocab) > 0


def test_prepare_pretraining_data_prepends_eos_and_enables_eos_aligned_batch_starts(tmp_path):
    train_text = tmp_path / "train.txt"
    valid_text = tmp_path / "valid.txt"
    train_text.write_text("hello world\nsecond document\n", encoding="utf-8")
    valid_text.write_text("validation one\nvalidation two\n", encoding="utf-8")

    train_cache = tmp_path / "train-tokens.npy"
    valid_cache = tmp_path / "valid-tokens.npy"
    train_dataset, _, tokenizer, train_document_ids, _ = prepare_pretraining_data(
        train_text_path=train_text,
        valid_text_path=valid_text,
        vocab_path=FIXTURES / "gpt2_vocab.json",
        merges_path=FIXTURES / "gpt2_merges.txt",
        train_cache_path=train_cache,
        valid_cache_path=valid_cache,
        return_document_ids=True,
    )

    eos_token_id = tokenizer.bytes_to_token_id[b"<|endoftext|>"]
    train_document_ids = np.asarray(train_document_ids, dtype=np.int64)
    start_mask = np.empty(len(train_document_ids), dtype=bool)
    start_mask[0] = True
    start_mask[1:] = train_document_ids[1:] != train_document_ids[:-1]
    assert np.all(np.asarray(train_dataset)[start_mask] == eos_token_id)

    loader = DataLoader(
        dataset=train_dataset,
        document_ids=train_document_ids,
        batch_size=4,
        context_length=2,
        device="cpu",
        rng=np.random.default_rng(0),
        document_boundary_sampling_probability=1.0,
    )
    x, _ = loader.get_batch()

    assert torch.all(x[:, 0] == eos_token_id)


def test_prepare_pretraining_data_can_cap_document_length(tmp_path):
    train_text = tmp_path / "train.txt"
    valid_text = tmp_path / "valid.txt"
    train_text.write_text("one two three four five six\nalpha beta gamma delta epsilon zeta\n", encoding="utf-8")
    valid_text.write_text("validation text with many pieces\nanother validation document here\n", encoding="utf-8")

    train_cache = tmp_path / "train-tokens.npy"
    valid_cache = tmp_path / "valid-tokens.npy"
    _, _, _, train_document_ids, valid_document_ids = prepare_pretraining_data(
        train_text_path=train_text,
        valid_text_path=valid_text,
        vocab_path=FIXTURES / "gpt2_vocab.json",
        merges_path=FIXTURES / "gpt2_merges.txt",
        train_cache_path=train_cache,
        valid_cache_path=valid_cache,
        return_document_ids=True,
        max_document_length=3,
    )

    train_counts = np.bincount(np.asarray(train_document_ids, dtype=np.int64))
    valid_counts = np.bincount(np.asarray(valid_document_ids, dtype=np.int64))

    assert train_counts.max() <= 3
    assert valid_counts.max() <= 3


def test_prepare_pretraining_data_rebuilds_cache_when_tokenizer_changes(tmp_path):
    train_text = tmp_path / "train.txt"
    valid_text = tmp_path / "valid.txt"
    train_text.write_text("hello hello world\n", encoding="utf-8")
    valid_text.write_text("hello hello world\n", encoding="utf-8")

    train_cache = tmp_path / "train-tokens.npy"
    valid_cache = tmp_path / "valid-tokens.npy"
    empty_merges = tmp_path / "merges-empty.txt"
    empty_merges.write_text("", encoding="utf-8")

    train_dataset, _, _ = prepare_pretraining_data(
        train_text_path=train_text,
        valid_text_path=valid_text,
        vocab_path=FIXTURES / "gpt2_vocab.json",
        merges_path=FIXTURES / "gpt2_merges.txt",
        train_cache_path=train_cache,
        valid_cache_path=valid_cache,
        force_rebuild=True,
    )
    rebuilt_dataset, _, rebuilt_tokenizer = prepare_pretraining_data(
        train_text_path=train_text,
        valid_text_path=valid_text,
        vocab_path=FIXTURES / "gpt2_vocab.json",
        merges_path=empty_merges,
        train_cache_path=train_cache,
        valid_cache_path=valid_cache,
        force_rebuild=False,
    )

    eos_token_id = rebuilt_tokenizer.bytes_to_token_id[b"<|endoftext|>"]
    expected_tokens = np.asarray(
        [eos_token_id, *rebuilt_tokenizer.encode(train_text.read_text(encoding="utf-8"))],
        dtype=np.int64,
    )

    assert not np.array_equal(np.asarray(train_dataset, dtype=np.int64), expected_tokens)
    np.testing.assert_array_equal(np.asarray(rebuilt_dataset, dtype=np.int64), expected_tokens)


def test_trainer_runs_and_saves_checkpoints(tmp_path):
    train_dataset = (np.arange(2048, dtype=np.int32) % 64).astype(np.int32)
    valid_dataset = (np.arange(1024, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    config = TrainerConfig(
        batch_size=4,
        context_length=8,
        max_iters=3,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_iters=1,
        lr_decay_iters=3,
        eval_interval=2,
        eval_iters=1,
        log_interval=1,
        checkpoint_interval=2,
        device="cpu",
        output_dir=tmp_path / "run",
    )

    trainer = Trainer(model, train_dataset, valid_dataset, config)
    history = trainer.train()

    assert trainer.iteration == 3
    assert any(entry["split"] == "train" for entry in history)
    assert any(entry["split"] == "eval" for entry in history)
    assert (config.output_dir / "latest.pt").exists()
    assert (config.output_dir / "best.pt").exists()
    assert (config.output_dir / "metrics.jsonl").exists()
    assert (config.output_dir / "trainer_config.json").exists()


def test_trainer_resume_restores_best_val_loss(tmp_path):
    dataset = (np.arange(1024, dtype=np.int32) % 64).astype(np.int32)
    config = TrainerConfig(
        batch_size=4,
        context_length=8,
        max_iters=1,
        device="cpu",
        output_dir=tmp_path / "run",
    )
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    trainer = Trainer(model, dataset, dataset, config)
    trainer.best_val_loss = 1.234
    checkpoint_path = trainer.save_checkpoint(tmp_path / "resume.pt")

    resumed_model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    resumed_trainer = Trainer(resumed_model, dataset, dataset, config)
    resumed_trainer.load_checkpoint(checkpoint_path)

    assert resumed_trainer.best_val_loss == 1.234


def test_trainer_supports_gradient_accumulation_and_reports_metrics(tmp_path):
    dataset = (np.arange(2048, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        tie_embeddings=True,
    )
    config = TrainerConfig(
        batch_size=2,
        context_length=8,
        max_iters=1,
        eval_interval=1,
        eval_iters=1,
        log_interval=1,
        checkpoint_interval=1,
        gradient_accumulation_steps=2,
        device="cpu",
        output_dir=tmp_path / "run",
    )

    trainer = Trainer(model, dataset, dataset, config)
    history = trainer.train()

    assert model.output[1].W is model.embedding.W
    assert history[0]["tokens_per_iter"] == 32
    assert history[0]["tokens_per_sec"] > 0
    metrics_lines = (config.output_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    first_metrics = json.loads(metrics_lines[0])
    assert "train_ce_loss" in first_metrics
    assert "tokens_per_sec" in first_metrics
    assert "grad_norm" in first_metrics
    assert "loss_spike" in first_metrics
    assert "grad_norm_spike" in first_metrics


def test_trainer_applies_runtime_schedules_and_lr_scaling(tmp_path):
    dataset = (np.arange(4096, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    config = TrainerConfig(
        batch_size=2,
        context_length=4,
        max_iters=2,
        learning_rate=1e-3,
        min_learning_rate=1e-3,
        warmup_iters=0,
        lr_decay_iters=2,
        eval_interval=2,
        eval_iters=1,
        log_interval=1,
        checkpoint_interval=2,
        device="cpu",
        output_dir=tmp_path / "run",
        batch_size_schedule=((1, 4),),
        context_length_schedule=((1, 6),),
        scale_lr_with_batch_size=True,
        loss_spike_threshold=1.01,
        grad_norm_spike_threshold=1.01,
    )

    trainer = Trainer(model, dataset, dataset, config)
    history = trainer.train()
    train_entries = [entry for entry in history if entry["split"] == "train"]

    assert len(train_entries) == 2
    assert train_entries[0]["batch_size"] == 2
    assert train_entries[0]["context_length"] == 4
    assert train_entries[0]["tokens_per_iter"] == 8
    assert train_entries[0]["lr"] == 1e-3

    assert train_entries[1]["batch_size"] == 4
    assert train_entries[1]["context_length"] == 6
    assert train_entries[1]["tokens_per_iter"] == 24
    assert train_entries[1]["lr"] == 1e-3 * np.sqrt(2.0)
    assert isinstance(train_entries[1]["loss_spike"], bool)
    assert isinstance(train_entries[1]["grad_norm_spike"], bool)


def test_trainer_effective_batch_size_accounts_for_accumulation_and_world_size(tmp_path):
    dataset = (np.arange(1024, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    config = TrainerConfig(
        batch_size=2,
        context_length=8,
        max_iters=1,
        gradient_accumulation_steps=3,
        device="cpu",
        output_dir=tmp_path / "run",
    )

    trainer = Trainer(model, dataset, dataset, config)
    trainer.world_size = 4
    trainer.base_effective_batch_size = trainer._effective_batch_size(trainer.base_batch_size)
    trainer.current_batch_size = 5

    assert trainer.base_effective_batch_size == 24
    assert trainer._effective_batch_size(trainer.current_batch_size) == 60


def test_trainer_schedules_weight_decay_with_learning_rate(tmp_path):
    dataset = (np.arange(1024, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    config = TrainerConfig(
        batch_size=2,
        context_length=8,
        max_iters=1,
        learning_rate=1e-3,
        weight_decay=0.1,
        device="cpu",
        output_dir=tmp_path / "run",
        schedule_weight_decay_with_lr=True,
    )

    trainer = Trainer(model, dataset, dataset, config)
    trainer._set_learning_rate(5e-4)

    decay_groups = [group for group in trainer.optimizer.param_groups if group.get("base_weight_decay", 0.0) > 0]
    no_decay_groups = [group for group in trainer.optimizer.param_groups if group.get("base_weight_decay", 0.0) == 0.0]

    assert decay_groups
    assert all(np.isclose(group["weight_decay"], 0.05) for group in decay_groups)
    assert all(group["weight_decay"] == 0.0 for group in no_decay_groups)


def test_trainer_schedules_weight_decay_with_custom_optimizer_without_compounding(tmp_path):
    dataset = (np.arange(1024, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    config = TrainerConfig(
        batch_size=2,
        context_length=8,
        max_iters=1,
        learning_rate=1e-3,
        weight_decay=0.1,
        device="cpu",
        output_dir=tmp_path / "run",
        schedule_weight_decay_with_lr=True,
    )

    trainer = Trainer(model, dataset, dataset, config, optimizer=optimizer)
    trainer._set_learning_rate(5e-4)
    weight_decay_after_first_update = max(group["weight_decay"] for group in trainer.optimizer.param_groups)
    trainer._set_learning_rate(2.5e-4)
    weight_decay_after_second_update = max(group["weight_decay"] for group in trainer.optimizer.param_groups)

    assert np.isclose(weight_decay_after_first_update, 0.05)
    assert np.isclose(weight_decay_after_second_update, 0.025)


def test_trainer_can_train_with_muon_optimizer(tmp_path):
    dataset = (np.arange(2048, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        tie_embeddings=True,
    )
    config = TrainerConfig(
        batch_size=4,
        context_length=8,
        max_iters=1,
        eval_interval=1,
        eval_iters=1,
        log_interval=1,
        checkpoint_interval=1,
        device="cpu",
        output_dir=tmp_path / "run",
        optimizer_name="muon",
    )

    trainer = Trainer(model, dataset, dataset, config)
    history = trainer.train()

    assert trainer.iteration == 1
    assert any(group.get("optimizer_type") == "muon" for group in trainer.optimizer.param_groups)
    assert history[0]["weight_decay"] > 0.0


def test_trainer_training_stages_update_attention_window_and_mtp_runtime(tmp_path):
    dataset = (np.arange(4096, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        max_mtp_tokens=3,
    )
    config = TrainerConfig(
        batch_size=2,
        context_length=4,
        max_iters=2,
        learning_rate=1e-3,
        min_learning_rate=1e-3,
        warmup_iters=0,
        lr_decay_iters=2,
        eval_interval=2,
        eval_iters=1,
        log_interval=1,
        checkpoint_interval=2,
        device="cpu",
        output_dir=tmp_path / "run",
        training_stages=(
            TrainingStage(
                start_iteration=1,
                batch_size=4,
                context_length=6,
                attention_window_size=2,
                mtp_weights=(1.0, 0.5, 0.25),
            ),
        ),
    )

    trainer = Trainer(model, dataset, dataset, config)
    history = trainer.train()
    train_entries = [entry for entry in history if entry["split"] == "train"]

    assert train_entries[0]["attention_window_size"] is None
    assert train_entries[0]["mtp_horizon"] == 1
    assert train_entries[1]["attention_window_size"] == 2
    assert train_entries[1]["mtp_horizon"] == 3
    assert train_entries[1]["mtp_weights"] == [1.0, 0.5, 0.25]
    assert trainer.raw_model.attention_window_size == 2


def test_training_schedule_can_restore_full_attention():
    schedule = TrainingSchedule(
        batch_size=2,
        context_length=8,
        attention_window_size=4,
        mtp_weights=(1.0,),
        stages=(
            TrainingStage(
                start_iteration=5,
                attention_window_size=None,
                override_attention_window_size=True,
            ),
        ),
    )

    assert schedule.resolve(0).attention_window_size == 4
    assert schedule.resolve(5).attention_window_size is None


def test_trainer_rejects_mtp_schedule_that_exceeds_model_capacity(tmp_path):
    dataset = (np.arange(1024, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        max_mtp_tokens=1,
    )
    config = TrainerConfig(
        batch_size=2,
        context_length=6,
        max_iters=1,
        device="cpu",
        output_dir=tmp_path / "run",
        mtp_weights=(1.0, 0.5),
    )

    with pytest.raises(ValueError, match=r"model\.max_mtp_tokens=1"):
        Trainer(model, dataset, dataset, config)


def test_trainer_multi_token_prediction_loss_matches_weighted_average(tmp_path):
    dataset = (np.arange(2048, dtype=np.int32) % 64).astype(np.int32)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        max_mtp_tokens=2,
    )
    config = TrainerConfig(
        batch_size=2,
        context_length=6,
        max_iters=1,
        device="cpu",
        output_dir=tmp_path / "run",
        mtp_weights=(1.0, 0.5),
    )

    trainer = Trainer(model, dataset, dataset, config)
    x, targets, document_ids, loss_mask = trainer.train_loader.get_batch(return_document_ids=True)
    hidden_states = trainer.training_model(x, document_ids=document_ids, return_hidden=True)
    logits_1, logits_2 = trainer.raw_model.compute_mtp_logits(hidden_states, num_targets=2)
    mask_1 = None if loss_mask is None else loss_mask[:, :, 0]
    mask_2 = None if loss_mask is None else loss_mask[:, :, 1]

    expected_loss = (
        trainer._compute_next_token_loss(logits_1, targets[:, :, 0], mask_1)
        + 0.5 * trainer._compute_next_token_loss(logits_2, targets[:, :, 1], mask_2)
    ) / 1.5
    actual_loss = trainer._compute_mtp_loss(hidden_states, targets, loss_mask)

    torch.testing.assert_close(actual_loss, expected_loss)
