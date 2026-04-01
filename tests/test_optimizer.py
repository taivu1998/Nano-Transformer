import numpy
import torch

from .adapters import get_adamw_cls, run_get_lr_cosine_schedule
from nano_transformer import TransformerLM
from nano_transformer.training import Muon, build_parameter_policies, create_optimizer, split_muon_params, split_weight_decay_params


def _optimize(opt_class) -> torch.Tensor:
    torch.manual_seed(42)
    model = torch.nn.Linear(3, 2, bias=False)
    opt = opt_class(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    # Use 1000 optimization steps for testing
    for _ in range(1000):
        opt.zero_grad()
        x = torch.rand(model.in_features)
        y_hat = model(x)
        y = torch.tensor([x[0] + x[1], -x[2]])
        loss = ((y - y_hat) ** 2).sum()
        loss.backward()
        opt.step()
    return model.weight.detach()


def test_adamw(numpy_snapshot):
    """
    Our reference implementation yields slightly different results than the
    PyTorch AdamW, since there are a couple different ways that you can apply
    weight decay that are equivalent in principle, but differ in practice due to
    floating point behavior. So, we test that the provided implementation matches
    _either_ our reference implementation's expected results or those from the PyTorch AdamW.
    """
    # expected_weights = torch.load(FIXTURES_PATH / "adamw_expected_params.pt")
    pytorch_weights = _optimize(torch.optim.AdamW)
    actual_weights = _optimize(get_adamw_cls())

    # Might need to exit early if the weights match pytorch, since that should also be valid
    matches_pytorch = torch.allclose(actual_weights, pytorch_weights, atol=1e-4)
    if matches_pytorch:
        return

    numpy_snapshot.assert_match(
        actual_weights,
        atol=1e-4,
    )


def test_get_lr_cosine_schedule():
    max_learning_rate = 1
    min_learning_rate = 1 * 0.1
    warmup_iters = 7
    cosine_cycle_iters = 21

    expected_lrs = [
        0,
        0.14285714285714285,
        0.2857142857142857,
        0.42857142857142855,
        0.5714285714285714,
        0.7142857142857143,
        0.8571428571428571,
        1.0,
        0.9887175604818206,
        0.9554359905560885,
        0.9018241671106134,
        0.8305704108364301,
        0.7452476826029011,
        0.6501344202803414,
        0.55,
        0.44986557971965857,
        0.3547523173970989,
        0.26942958916356996,
        0.19817583288938662,
        0.14456400944391146,
        0.11128243951817937,
        0.1,
        0.1,
        0.1,
        0.1,
    ]
    actual_lrs = [
        run_get_lr_cosine_schedule(
            it=it,
            max_learning_rate=max_learning_rate,
            min_learning_rate=min_learning_rate,
            warmup_iters=warmup_iters,
            cosine_cycle_iters=cosine_cycle_iters,
        )
        for it in range(25)
    ]
    numpy.testing.assert_allclose(numpy.array(actual_lrs), numpy.array(expected_lrs))


def test_split_weight_decay_params_sends_only_matrix_params_to_decay():
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 4),
        torch.nn.LayerNorm(4),
    )
    decay_params, no_decay_params = split_weight_decay_params(model)

    assert any(param is model[0].weight for param in decay_params)
    assert any(param is model[0].bias for param in no_decay_params)
    assert any(param is model[1].weight for param in no_decay_params)
    assert any(param is model[1].bias for param in no_decay_params)


def test_split_weight_decay_params_excludes_token_embeddings():
    model = TransformerLM(
        vocab_size=32,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        tie_embeddings=True,
    )

    decay_params, no_decay_params = split_weight_decay_params(model)

    assert all(param is not model.embedding.W for param in decay_params)
    assert any(param is model.embedding.W for param in no_decay_params)


def test_split_muon_params_routes_hidden_matrices_to_muon():
    model = TransformerLM(
        vocab_size=32,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        tie_embeddings=False,
    )

    muon_params, adam_decay_params, adam_no_decay_params = split_muon_params(model)

    assert any(param is model.transformer[0].mha.WQKV.W for param in muon_params)
    assert any(param is model.transformer[0].mha.WO.W for param in muon_params)
    assert any(param is model.embedding.W for param in adam_no_decay_params)
    assert any(param is model.output[1].W for param in adam_decay_params)
    assert all(param is not model.embedding.W for param in muon_params)
    assert all(param is not model.output[1].W for param in muon_params)


def test_split_weight_decay_params_decays_untied_output_head():
    model = TransformerLM(
        vocab_size=32,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        tie_embeddings=False,
    )

    decay_params, no_decay_params = split_weight_decay_params(model)

    assert any(param is model.output[1].W for param in decay_params)
    assert all(param is not model.output[1].W for param in no_decay_params)


def test_muon_updates_matrix_parameters():
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(6, 4))
    optimizer = Muon([weight], lr=1e-2, weight_decay=0.01)
    before = weight.detach().clone()

    loss = weight.square().sum()
    loss.backward()
    optimizer.step()

    assert not torch.allclose(weight.detach(), before)


def test_build_parameter_policies_preserves_optimizer_intent():
    model = TransformerLM(
        vocab_size=32,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        tie_embeddings=False,
    )

    policies = build_parameter_policies(model, optimizer_name="muon", cautious_weight_decay=True)

    assert policies["embedding.W"].use_weight_decay is False
    assert policies["transformer.0.mha.WQKV.W"].optimizer_type == "muon"
    assert policies["transformer.0.mha.WQKV.W"].cautious_weight_decay is True
    assert policies["output.1.W"].optimizer_type == "adamw"
    assert policies["output.1.W"].use_weight_decay is True


def test_create_optimizer_carries_parameter_metadata_and_cautious_flag():
    model = TransformerLM(
        vocab_size=32,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
        tie_embeddings=False,
    )

    optimizer = create_optimizer(
        model,
        optimizer_name="muon",
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        device_type="cpu",
        cautious_weight_decay=True,
    )

    assert any("transformer.0.mha.WQKV.W" in group.get("parameter_names", []) for group in optimizer.param_groups)
    assert any(
        group.get("cautious_weight_decay")
        for group in optimizer.param_groups
        if group.get("base_weight_decay", 0.0) > 0.0
    )
