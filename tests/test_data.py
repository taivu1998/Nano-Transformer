import math
from collections import Counter

import numpy as np
import pytest
import torch

from .adapters import run_get_batch
from nano_transformer.training import DataLoader


def test_get_batch():
    dataset = np.arange(0, 100)
    context_length = 7
    batch_size = 32
    device = "cpu"

    # Sanity check to make sure that the random samples are indeed somewhat random.
    starting_indices = Counter()
    num_iters = 1000
    for _ in range(num_iters):
        x, y = run_get_batch(
            dataset=dataset,
            batch_size=batch_size,
            context_length=context_length,
            device=device,
        )

        # Make sure the shape is correct
        assert x.shape == (batch_size, context_length)
        assert y.shape == (batch_size, context_length)

        # Make sure the y's are always offset by 1
        np.testing.assert_allclose((x + 1).detach().numpy(), y.detach().numpy())

        starting_indices.update(x[:, 0].tolist())

    # Make sure we never sample an invalid start index
    num_possible_starting_indices = len(dataset) - context_length
    assert max(starting_indices) == num_possible_starting_indices - 1
    assert min(starting_indices) == 0
    # Expected # of times that we see each starting index
    expected_count = (num_iters * batch_size) / num_possible_starting_indices
    standard_deviation = math.sqrt(
        (num_iters * batch_size) * (1 / num_possible_starting_indices) * (1 - (1 / num_possible_starting_indices))
    )
    # Range for expected outcomes (mu +/- 5sigma). For a given index,
    # this should happen 99.99994% of the time of the time.
    # So, in the case where we have 93 possible start indices,
    # the entire test should pass with 99.9944202% of the time
    occurrences_lower_bound = expected_count - 5 * standard_deviation
    occurrences_upper_bound = expected_count + 5 * standard_deviation

    for starting_index, count in starting_indices.items():
        if count < occurrences_lower_bound:
            raise ValueError(
                f"Starting index {starting_index} occurs {count} times, but expected at least {occurrences_lower_bound}"
            )
        if count > occurrences_upper_bound:
            raise ValueError(
                f"Starting index {starting_index} occurs {count} times, but expected at most {occurrences_upper_bound}"
            )

    with pytest.raises((RuntimeError, AssertionError)) as excinfo:
        # We're assuming that cuda:99 is an invalid device ordinal.
        # Just adding this here to make sure that the device flag is
        # being handled.
        run_get_batch(
            dataset=dataset,
            batch_size=batch_size,
            context_length=context_length,
            device="cuda:99",
        )
        assert "CUDA error" in str(excinfo.value) or "Torch not compiled with CUDA enabled" in str(excinfo.value)


def test_get_batch_can_return_document_ids_and_boundary_loss_mask():
    dataset = np.arange(12, dtype=np.int32)
    document_ids = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3], dtype=np.int32)
    loader = DataLoader(
        dataset=dataset,
        document_ids=document_ids,
        batch_size=4,
        context_length=3,
        device="cpu",
        rng=np.random.default_rng(0),
    )

    x, y, x_document_ids, loss_mask = loader.get_batch(return_document_ids=True)

    assert x.shape == (4, 3)
    assert y.shape == (4, 3)
    assert x_document_ids is not None
    assert loss_mask is not None
    torch.testing.assert_close((x + 1).to(torch.long), y.to(torch.long))
    assert torch.equal(loss_mask, x_document_ids == torch.from_numpy(document_ids[(x + 1).numpy()]))


def test_get_batch_can_prefer_document_boundaries():
    dataset = np.arange(24, dtype=np.int32)
    document_ids = np.repeat(np.arange(6, dtype=np.int32), 4)
    loader = DataLoader(
        dataset=dataset,
        document_ids=document_ids,
        batch_size=8,
        context_length=3,
        device="cpu",
        rng=np.random.default_rng(0),
        document_boundary_sampling_probability=1.0,
    )

    boundary_starts = {0, 4, 8, 12, 16, 20}
    observed_starts: set[int] = set()
    for _ in range(16):
        x, _ = loader.get_batch()
        batch_starts = set(x[:, 0].tolist())
        assert batch_starts.issubset(boundary_starts)
        observed_starts.update(batch_starts)

    assert len(observed_starts) > 1
