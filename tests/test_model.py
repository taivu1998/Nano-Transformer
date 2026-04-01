from einops import rearrange
import numpy
import pytest
import torch
import torch.nn.functional as F

from .adapters import (
    run_multihead_self_attention_with_rope,
    run_rope,
    run_silu,
    run_multihead_self_attention,
    run_swiglu,
    run_rmsnorm,
    run_scaled_dot_product_attention,
    run_transformer_block,
    run_transformer_lm,
    run_linear,
    run_embedding,
)
from nano_transformer.model import MultiHeadSelfAttention, RotaryPositionalEmbedding, TransformerBlock, TransformerLM, apply_qk_norm


def test_linear(numpy_snapshot, ts_state_dict, in_embeddings, d_model, d_ff):
    w1_weight = ts_state_dict[0]["layers.0.ffn.w1.weight"]
    output = run_linear(
        d_in=d_model,
        d_out=d_ff,
        weights=w1_weight,
        in_features=in_embeddings,
    )
    numpy_snapshot.assert_match(output)


def test_embedding(numpy_snapshot, ts_state_dict, in_indices, vocab_size, d_model):
    embedding_weight = ts_state_dict[0]["token_embeddings.weight"]
    output = run_embedding(
        vocab_size=vocab_size,
        d_model=d_model,
        weights=embedding_weight,
        token_ids=in_indices,
    )
    numpy_snapshot.assert_match(output)


def test_swiglu(numpy_snapshot, ts_state_dict, in_embeddings, d_model, d_ff):
    w1_weight, w2_weight, w3_weight = [ts_state_dict[0][f"layers.0.ffn.{k}.weight"] for k in ["w1", "w2", "w3"]]

    actual_output = run_swiglu(
        d_model=d_model,
        d_ff=d_ff,
        w1_weight=w1_weight,
        w2_weight=w2_weight,
        w3_weight=w3_weight,
        in_features=in_embeddings,
    )
    numpy_snapshot.assert_match(actual_output, atol=1e-5)


def test_scaled_dot_product_attention(numpy_snapshot, q, k, v, mask):
    actual_output = run_scaled_dot_product_attention(Q=q, K=k, V=v, mask=mask)
    numpy_snapshot.assert_match(
        actual_output,
        atol=1e-6,
    )


def test_4d_scaled_dot_product_attention(numpy_snapshot, q, k, v, mask):
    # Shape: (batch_size, num_heads, seq_len, d_k)
    q, k, v = (rearrange(x, "(batch head) seq d -> batch head seq d", head=2) for x in (q, k, v))
    mask = rearrange(mask, "(batch head) query key -> batch head query key", head=2)

    actual_output = run_scaled_dot_product_attention(Q=q, K=k, V=v, mask=mask)
    numpy_snapshot.assert_match(
        actual_output,
        atol=1e-6,
    )


def test_multihead_self_attention(numpy_snapshot, in_embeddings, d_model, n_heads, ts_state_dict):
    d, _ = ts_state_dict
    q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight = [
        d[f"layers.0.attn.{k}_proj.weight"] for k in ["q", "k", "v", "output"]
    ]
    actual_output = run_multihead_self_attention(
        d_model=d_model,
        num_heads=n_heads,
        q_proj_weight=q_proj_weight,
        k_proj_weight=k_proj_weight,
        v_proj_weight=v_proj_weight,
        o_proj_weight=o_proj_weight,
        in_features=in_embeddings,
    )
    numpy_snapshot.assert_match(actual_output, atol=1e-6)


def test_multihead_self_attention_requires_divisible_head_dim():
    with pytest.raises(ValueError, match="d_model must be divisible by num_heads"):
        MultiHeadSelfAttention(d_model=10, num_heads=4, use_rope=False)


def test_multihead_self_attention_with_rope(
    numpy_snapshot, in_embeddings, d_model, n_heads, ts_state_dict, n_keys, theta, pos_ids
):
    d, _ = ts_state_dict
    q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight = [
        d[f"layers.0.attn.{k}_proj.weight"] for k in ["q", "k", "v", "output"]
    ]
    pos_ids = rearrange(pos_ids, "seq -> 1 seq")
    actual_output = run_multihead_self_attention_with_rope(
        d_model=d_model,
        num_heads=n_heads,
        max_seq_len=n_keys,
        theta=theta,
        q_proj_weight=q_proj_weight,
        k_proj_weight=k_proj_weight,
        v_proj_weight=v_proj_weight,
        o_proj_weight=o_proj_weight,
        in_features=in_embeddings,
        token_positions=pos_ids,
    )
    numpy_snapshot.assert_match(actual_output, atol=1e-6)


def test_transformer_lm(
    numpy_snapshot, vocab_size, n_keys, d_model, n_layers, n_heads, d_ff, theta, ts_state_dict, in_indices
):
    state_dict, _ = ts_state_dict

    actual_output = run_transformer_lm(
        vocab_size=vocab_size,
        context_length=n_keys,
        d_model=d_model,
        num_layers=n_layers,
        num_heads=n_heads,
        d_ff=d_ff,
        rope_theta=theta,
        weights=state_dict,
        in_indices=in_indices,
    )
    numpy_snapshot.assert_match(actual_output, atol=1e-4, rtol=1e-2)


def test_transformer_lm_truncated_input(
    numpy_snapshot, vocab_size, n_keys, d_model, n_layers, n_heads, d_ff, theta, ts_state_dict, in_indices
):
    in_indices_truncated = in_indices[..., : in_indices.shape[-1] // 2]
    truncated_actual_output = run_transformer_lm(
        vocab_size=vocab_size,
        context_length=n_keys,
        d_model=d_model,
        num_layers=n_layers,
        num_heads=n_heads,
        d_ff=d_ff,
        rope_theta=theta,
        weights=ts_state_dict[0],
        in_indices=in_indices_truncated,
    )

    numpy_snapshot.assert_match(
        truncated_actual_output,
        atol=1e-4,
    )


def test_transformer_block(numpy_snapshot, ts_state_dict, in_embeddings, d_model, n_heads, d_ff, n_keys, theta):
    block_weights = {k.replace("layers.0.", ""): v for k, v in ts_state_dict[0].items() if "layers.0." in k}

    actual_output = run_transformer_block(
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=n_keys,
        theta=theta,
        weights=block_weights,
        in_features=in_embeddings,
    )
    numpy_snapshot.assert_match(
        actual_output,
        atol=1e-6,
    )


def test_rmsnorm(numpy_snapshot, ts_state_dict, in_embeddings):
    state_dict, _ = ts_state_dict
    reference_weights = state_dict["layers.1.ln1.weight"]
    d_model = reference_weights.shape[0]

    actual_output = run_rmsnorm(d_model=d_model, eps=1e-5, weights=reference_weights, in_features=in_embeddings)

    numpy_snapshot.assert_match(actual_output, atol=1e-6)


def test_rope(numpy_snapshot, in_embeddings, d_model, theta, n_queries, pos_ids):
    output = run_rope(
        d_model, theta=theta, max_seq_len=n_queries, in_query_or_key=in_embeddings, token_positions=pos_ids
    )
    numpy_snapshot.assert_match(output, atol=1e-6)


def test_rope_cache_respects_requested_device():
    rope = RotaryPositionalEmbedding(theta=10000.0, d_k=8, max_seq_len=16, device=torch.device("meta"))
    assert rope.cos_matrix.device.type == "meta"
    assert rope.sin_matrix.device.type == "meta"


def test_silu_matches_pytorch():
    x = torch.tensor(
        [
            [0.2352, 0.9259, 0.5189, 0.4725, 0.9730],
            [0.7581, 0.9692, 0.2129, 0.9345, 0.0149],
        ]
    )
    expected_output = F.silu(x)
    actual_output = run_silu(x)
    numpy.testing.assert_allclose(actual_output.detach().numpy(), expected_output.detach().numpy(), atol=1e-6)


def test_transformer_lm_final_logit_softcap_bounds_output():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=64,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        final_logit_softcap=1.5,
    )
    logits = model(torch.randint(0, 64, (2, 6)))

    assert logits.abs().max().item() <= 1.5 + 1e-6


def test_transformer_lm_from_legacy_config_keeps_qk_norm_disabled():
    model = TransformerLM.from_config(
        {
            "vocab_size": 64,
            "context_length": 8,
            "d_model": 16,
            "num_layers": 2,
            "num_heads": 4,
            "d_ff": 32,
            "rope_theta": 10000.0,
        }
    )

    assert model.use_qk_norm is False


def test_qk_norm_normalizes_last_dimension_rms():
    x = torch.randn(2, 3, 4, 8)

    normalized = apply_qk_norm(x, eps=1e-6)
    rms = torch.sqrt(torch.mean(normalized.to(torch.float32).square(), dim=-1))

    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-5, rtol=1e-5)


def test_sliding_window_attention_matches_allowed_subset_without_rope():
    torch.manual_seed(0)
    full_attention = MultiHeadSelfAttention(
        d_model=8,
        num_heads=2,
        use_rope=False,
        attention_window_size=2,
        attention_global_tokens=1,
        use_qk_norm=False,
        zero_init_output=False,
    )
    subset_attention = MultiHeadSelfAttention(
        d_model=8,
        num_heads=2,
        use_rope=False,
        use_qk_norm=False,
        zero_init_output=False,
    )
    subset_attention.load_state_dict(full_attention.state_dict())

    x = torch.randn(1, 4, 8)
    full_output = full_attention(x)
    subset_output = subset_attention(x[:, [0, 2, 3], :])

    torch.testing.assert_close(full_output[:, -1, :], subset_output[:, -1, :], atol=1e-6, rtol=1e-6)


def test_zero_init_residual_branch_output_projections():
    block = TransformerBlock(
        d_model=16,
        num_heads=4,
        d_ff=32,
        max_seq_len=8,
        theta=10000.0,
        zero_init_residual=True,
    )

    assert torch.count_nonzero(block.mha.WO.W).item() == 0
    assert torch.count_nonzero(block.ff.W2).item() == 0


def test_multihead_attention_loads_legacy_split_qkv_state_dict():
    torch.manual_seed(0)
    attention = MultiHeadSelfAttention(
        d_model=8,
        num_heads=2,
        num_kv_heads=1,
        use_rope=False,
        use_qk_norm=False,
        zero_init_output=False,
    )
    q_weight = torch.randn(8, 8)
    k_weight = torch.randn(4, 8)
    v_weight = torch.randn(4, 8)
    o_weight = torch.randn(8, 8)

    attention.load_state_dict(
        {
            "WQ.W": q_weight,
            "WK.W": k_weight,
            "WV.W": v_weight,
            "WO.W": o_weight,
        }
    )

    merged_q, merged_k, merged_v = attention.WQKV.split_weights()
    torch.testing.assert_close(merged_q, q_weight)
    torch.testing.assert_close(merged_k, k_weight)
    torch.testing.assert_close(merged_v, v_weight)


def test_transformer_lm_exposes_multi_token_prediction_heads():
    model = TransformerLM(
        vocab_size=32,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        max_mtp_tokens=3,
    )
    hidden_states = model(torch.randint(0, 32, (2, 5)), return_hidden=True)
    logits = model.compute_mtp_logits(hidden_states, num_targets=3)

    assert len(logits) == 3
    assert all(logit.shape == (2, 5, 32) for logit in logits)


def test_transformer_lm_can_update_attention_window_size_runtime():
    model = TransformerLM(
        vocab_size=32,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        attention_window_size=4,
    )

    model.set_attention_window_size(2)

    assert model.attention_window_size == 2
    assert all(block.mha.attention_window_size == 2 for block in model.transformer)
