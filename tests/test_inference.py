import torch

from nano_transformer import (
    KVCache,
    TransformerLM,
    branch_kv_caches,
    decode_greedy,
    decode_step,
    decode_top_k,
    decode_top_p,
    generate,
    prefill,
)


def test_decode_greedy_selects_argmax():
    logits = torch.tensor([[0.2, 4.0, 1.5], [3.0, 0.1, 2.9]])
    actual = decode_greedy(logits)
    expected = torch.tensor([1, 0])
    assert torch.equal(actual, expected)


def test_decode_top_k_stays_within_k_most_likely_tokens():
    torch.manual_seed(0)
    logits = torch.tensor([[1.0, 5.0, 3.0, 4.0]])
    seen = {decode_top_k(logits, k=2).item() for _ in range(32)}
    assert seen.issubset({1, 3})


def test_decode_top_p_stays_within_nucleus():
    torch.manual_seed(0)
    logits = torch.tensor([[10.0, 1.0, 0.0, -1.0]])
    seen = {decode_top_p(logits, p=0.7).item() for _ in range(32)}
    assert seen == {0}


def test_kv_cache_appends_new_tokens():
    cache = KVCache()
    k1 = torch.randn(2, 4, 3, 8)
    v1 = torch.randn(2, 4, 3, 8)
    k2 = torch.randn(2, 4, 2, 8)
    v2 = torch.randn(2, 4, 2, 8)

    cache.update(k1, v1)
    full_k, full_v = cache.update(k2, v2)

    assert cache.get_seq_len() == 5
    assert full_k.shape == (2, 4, 5, 8)
    assert full_v.shape == (2, 4, 5, 8)


def test_transformer_lm_cached_logits_match_full_forward():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=128,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
    )
    model.eval()

    prompt = torch.randint(0, 128, (2, 5))
    next_token = torch.randint(0, 128, (2, 1))
    full_sequence = torch.cat((prompt, next_token), dim=1)

    full_logits = model(full_sequence)
    _, caches = model(prompt, use_cache=True)
    cached_logits, updated_caches = model(next_token, kv_caches=caches, use_cache=True)

    assert len(updated_caches) == model.num_layers
    torch.testing.assert_close(cached_logits[:, -1, :], full_logits[:, -1, :], atol=1e-5, rtol=1e-5)


def test_generate_matches_without_cache_for_greedy():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=64,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
    )
    model.eval()

    prompt = torch.randint(0, 64, (2, 4))
    cached = generate(model, prompt, max_new_tokens=4, strategy="greedy", use_kv_cache=True)
    uncached = generate(model, prompt, max_new_tokens=4, strategy="greedy", use_kv_cache=False)

    assert torch.equal(cached, uncached)


def test_generate_rejects_empty_prompt_without_bos_token():
    model = TransformerLM(
        vocab_size=64,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
    )

    try:
        generate(model, torch.empty(0, dtype=torch.long), max_new_tokens=2)
    except ValueError as exc:
        assert "bos_token_id" in str(exc)
    else:
        raise AssertionError("Expected empty prompts without bos_token_id to raise ValueError.")


def test_generate_supports_empty_prompt_with_bos_token():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=64,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
    )
    output = generate(model, torch.empty(0, dtype=torch.long), max_new_tokens=3, bos_token_id=0)

    assert output.shape == (3,)


def test_model_generate_method_uses_decoding_helper():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=64,
        context_length=12,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
    )
    prompt = torch.randint(0, 64, (4,))
    generated = model.generate(prompt, max_new_tokens=3, strategy="greedy")
    assert generated.shape == (7,)


def test_transformer_lm_rejects_inconsistent_cache_lengths():
    model = TransformerLM(
        vocab_size=64,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
    )
    cache_a = KVCache(
        keys=torch.randn(2, 4, 3, 8),
        values=torch.randn(2, 4, 3, 8),
    )
    cache_b = KVCache(
        keys=torch.randn(2, 4, 2, 8),
        values=torch.randn(2, 4, 2, 8),
    )

    try:
        model(torch.randint(0, 64, (2, 1)), kv_caches=[cache_a, cache_b], use_cache=True)
    except ValueError as exc:
        assert "sequence length" in str(exc)
    else:
        raise AssertionError("Expected inconsistent KV cache lengths to raise ValueError.")


def test_transformer_lm_rejects_cache_batch_mismatch():
    model = TransformerLM(
        vocab_size=64,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
    )
    cache = KVCache(
        keys=torch.randn(1, 4, 3, 8),
        values=torch.randn(1, 4, 3, 8),
    )

    try:
        model(torch.randint(0, 64, (2, 1)), kv_caches=[cache, cache], use_cache=True)
    except ValueError as exc:
        assert "batch size" in str(exc)
    else:
        raise AssertionError("Expected KV cache batch mismatch to raise ValueError.")


def test_prefill_branching_matches_batched_prefill():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=64,
        context_length=12,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
    )
    model.eval()

    prompt = torch.randint(0, 64, (1, 4))
    logits, caches = prefill(model, prompt, total_seq_len=8)
    branched_caches = branch_kv_caches(caches, batch_size=3)
    branched_logits = logits.expand(3, -1, -1).clone()

    repeated_prompt = prompt.expand(3, -1).clone()
    _, repeated_caches = prefill(model, repeated_prompt, total_seq_len=8)
    next_token = torch.argmax(branched_logits[:, -1, :], dim=-1, keepdim=True)

    branch_step_logits, _ = decode_step(model, next_token, branched_caches)
    repeated_step_logits, _ = decode_step(model, next_token, repeated_caches)

    torch.testing.assert_close(branch_step_logits, repeated_step_logits, atol=1e-5, rtol=1e-5)


def test_transformer_lm_supports_gqa_kv_cache():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=64,
        context_length=12,
        d_model=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        d_ff=64,
        rope_theta=10000.0,
    )
    prompt = torch.randint(0, 64, (2, 4))
    logits, caches = model(prompt, use_cache=True)

    assert logits.shape == (2, 4, 64)
    assert len(caches) == model.num_layers
    assert caches[0].keys is not None
    assert caches[0].keys.shape[1] == 2


def test_document_masking_matches_running_the_document_alone():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=None,
    )
    model.eval()

    packed = torch.tensor([[10, 11, 20, 21]])
    document_ids = torch.tensor([[0, 0, 1, 1]])
    standalone = torch.tensor([[20, 21]])

    packed_logits = model(packed, document_ids=document_ids)
    standalone_logits = model(standalone)

    torch.testing.assert_close(packed_logits[:, 2:, :], standalone_logits, atol=1e-5, rtol=1e-5)
