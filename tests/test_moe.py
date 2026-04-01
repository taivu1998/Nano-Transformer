import torch
import torch.nn.functional as F

from nano_transformer import MoESwiGLU, SwiGLU, TopKRouter, TransformerLM


def _naive_moe_forward(module: MoESwiGLU, x: torch.Tensor) -> torch.Tensor:
    x_flat = x.reshape(-1, module.d_model)
    router_logits, topk_weights, topk_indices = module.router.route_tokens(x)
    del router_logits
    topk_weights = topk_weights.reshape(-1, module.num_experts_per_token)
    topk_indices = topk_indices.reshape(-1, module.num_experts_per_token)

    outputs = []
    for token_idx in range(x_flat.size(0)):
        token_out = torch.zeros(module.d_model, dtype=x.dtype, device=x.device)
        for route_idx in range(module.num_experts_per_token):
            expert_idx = topk_indices[token_idx, route_idx].item()
            weight = topk_weights[token_idx, route_idx]
            hidden_1 = x_flat[token_idx] @ module.W1[expert_idx].T
            hidden_3 = x_flat[token_idx] @ module.W3[expert_idx].T
            hidden = F.silu(hidden_1) * hidden_3
            expert_out = hidden @ module.W2[expert_idx].T
            token_out = token_out + weight * expert_out
        outputs.append(token_out)

    return torch.stack(outputs, dim=0).reshape_as(x)


def test_topk_router_returns_normalized_topk_weights():
    torch.manual_seed(0)
    router = TopKRouter(d_model=8, num_experts=4, num_experts_per_token=2)
    x = torch.randn(2, 3, 8)

    router_logits, topk_weights, topk_indices = router.route_tokens(x)

    assert router_logits.shape == (2, 3, 4)
    assert topk_weights.shape == (2, 3, 2)
    assert topk_indices.shape == (2, 3, 2)
    torch.testing.assert_close(topk_weights.sum(dim=-1), torch.ones(2, 3), atol=1e-6, rtol=1e-6)
    assert topk_indices.min().item() >= 0
    assert topk_indices.max().item() < 4


def test_vectorized_moe_matches_naive_reference():
    torch.manual_seed(0)
    moe = MoESwiGLU(d_model=8, d_ff=16, num_experts=4, num_experts_per_token=2)
    x = torch.randn(2, 3, 8)

    actual = moe(x)
    expected = _naive_moe_forward(moe, x)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_transformer_lm_can_mix_dense_and_moe_layers():
    model = TransformerLM(
        vocab_size=64,
        context_length=12,
        d_model=16,
        num_layers=3,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        num_experts=4,
        num_experts_per_token=2,
        moe_layers=[1],
    )

    assert isinstance(model.transformer[0].ff, SwiGLU)
    assert isinstance(model.transformer[1].ff, MoESwiGLU)
    assert isinstance(model.transformer[2].ff, SwiGLU)


def test_transformer_lm_moe_cached_logits_match_full_forward():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=128,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
        num_experts=4,
        num_experts_per_token=2,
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


def test_moe_capacity_and_losses_are_reported():
    torch.manual_seed(0)
    moe = MoESwiGLU(
        d_model=8,
        d_ff=16,
        num_experts=4,
        num_experts_per_token=2,
        capacity_factor=0.25,
        min_capacity=1,
        aux_loss_coef=0.1,
        z_loss_coef=0.01,
    )
    x = torch.randn(4, 4, 8)

    output = moe(x)
    stats = moe.last_routing_stats

    assert output.shape == x.shape
    assert stats is not None
    assert stats.capacity == 2
    assert stats.dropped_tokens > 0
    assert stats.tokens_dispatched < x.size(0) * x.size(1) * moe.num_experts_per_token
    assert stats.aux_loss.item() > 0
    assert stats.z_loss.item() > 0


def test_transformer_lm_collects_moe_metrics():
    torch.manual_seed(0)
    model = TransformerLM(
        vocab_size=64,
        context_length=12,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        num_experts=4,
        num_experts_per_token=2,
        moe_capacity_factor=0.25,
        moe_aux_loss_coef=0.1,
        moe_z_loss_coef=0.01,
    )

    _ = model(torch.randint(0, 64, (2, 6)))
    metrics = model.last_moe_metrics

    assert metrics["aux_loss"].item() > 0
    assert metrics["z_loss"].item() > 0
    assert len(metrics["capacities"]) == model.num_layers


def test_shared_experts_contribute_even_without_routed_experts():
    torch.manual_seed(0)
    moe = MoESwiGLU(
        d_model=4,
        d_ff=6,
        num_experts=2,
        num_experts_per_token=1,
        num_shared_experts=1,
    )
    x = torch.randn(2, 3, 4)

    with torch.no_grad():
        moe.W1.zero_()
        moe.W2.zero_()
        moe.W3.zero_()

    actual = moe(x)
    x_flat = x.reshape(-1, moe.d_model)
    expected_hidden = F.silu(x_flat @ moe.shared_W1[0].T) * (x_flat @ moe.shared_W3[0].T)
    expected = (expected_hidden @ moe.shared_W2[0].T).reshape_as(x)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_bias_balancing_updates_router_bias_and_disables_aux_loss():
    torch.manual_seed(0)
    router = TopKRouter(
        d_model=4,
        num_experts=4,
        num_experts_per_token=1,
        balance_strategy="bias",
        bias_update_rate=0.5,
        aux_loss_coef=0.25,
    )
    x = torch.ones(16, 4)
    with torch.no_grad():
        router.W.zero_()
        router.W[0].fill_(2.0)

    bias_before = router.expert_bias.clone()
    routing = router.build_routing(x, output_dtype=x.dtype)
    stats = routing["stats"]

    assert not torch.equal(router.expert_bias, bias_before)
    assert stats.balance_strategy == "bias"
    assert stats.aux_loss.item() == 0.0
    assert stats.top1_load[0].item() > 0.9


def test_bias_balancing_does_not_update_router_bias_in_eval_mode():
    torch.manual_seed(0)
    router = TopKRouter(
        d_model=4,
        num_experts=4,
        num_experts_per_token=1,
        balance_strategy="bias",
        bias_update_rate=0.5,
    )
    router.eval()
    x = torch.ones(16, 4)
    with torch.no_grad():
        router.W.zero_()
        router.W[0].fill_(2.0)

    bias_before = router.expert_bias.clone()
    _ = router.build_routing(x, output_dtype=x.dtype)

    torch.testing.assert_close(router.expert_bias, bias_before)


def test_aux_loss_uses_synchronized_global_routing_stats(monkeypatch):
    torch.manual_seed(0)
    router = TopKRouter(
        d_model=4,
        num_experts=4,
        num_experts_per_token=1,
        balance_strategy="aux_loss",
        aux_loss_coef=0.25,
    )
    global_top1_load = torch.tensor([0.5, 0.25, 0.125, 0.125], dtype=torch.float32)
    global_expert_importance = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)

    def fake_sync(*, top1_counts, router_probs, expert_load, num_tokens):
        del top1_counts, router_probs, num_tokens
        return global_top1_load, global_expert_importance, expert_load

    monkeypatch.setattr(router, "_synchronize_routing_stats", fake_sync)
    stats = router.build_routing(torch.randn(8, 4), output_dtype=torch.float32)["stats"]

    expected_aux = router.aux_loss_coef * router.num_experts * torch.sum(global_top1_load * global_expert_importance)
    torch.testing.assert_close(stats.aux_loss, expected_aux)
