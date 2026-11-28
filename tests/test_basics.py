"""Quick sanity checks. Run with: pytest -q"""
import math

import numpy as np
import torch

from ffrepro import InputMapping, FourierFeatureMLP, make_splits


def test_output_dims():
    assert InputMapping("none").out_dim == 2
    assert InputMapping("basic").out_dim == 4
    assert InputMapping("positional", num_freqs=256).out_dim == 512
    assert InputMapping("gaussian", num_freqs=256).out_dim == 512


def test_kernel_is_stationary():
    """Paper Eq. 6: gamma(v1)^T gamma(v2) depends only on v1 - v2."""
    g = InputMapping("gaussian", sigma=10.0, seed=0)
    v1, v2 = torch.tensor([[0.1, 0.2]]), torch.tensor([[0.3, 0.25]])
    shift = torch.tensor([[0.37, -0.11]])
    k = (g(v1) * g(v2)).sum()
    k_shifted = (g(v1 + shift) * g(v2 + shift)).sum()
    assert torch.allclose(k, k_shifted, atol=1e-3)


def test_same_seed_same_b():
    a = InputMapping("gaussian", seed=3).B
    b = InputMapping("gaussian", seed=3).B
    assert torch.equal(a, b)


def test_model_output_range():
    m = FourierFeatureMLP(InputMapping("gaussian"))
    y = m(torch.rand(100, 2))
    assert y.shape == (100, 3) and y.min() >= 0 and y.max() <= 1


def test_splits():
    img = np.random.rand(512, 512, 3).astype(np.float32)
    s = make_splits(img)
    assert s["train"][0].shape == (256 * 256, 2)
    assert s["test"][0].shape == (256 * 256, 2)
    assert s["train"][0].max() < 1 and s["train"][0].min() >= 0
    # train and test grids must not overlap
    assert not torch.isclose(s["train"][0][0], s["test"][0][0]).all()


def test_positional_matches_official_code():
    """Official notebook: bvals = 2.**linspace(0, scale, 128) - 1, one block per axis."""
    b = InputMapping("positional", num_freqs=256, sigma=6.0).B
    assert b.shape == (256, 2)
    x_freqs, y_freqs = b[:128, 0], b[128:, 1]
    expected = 2.0 ** torch.linspace(0, 6.0, 128) - 1
    assert torch.allclose(x_freqs, expected) and torch.allclose(y_freqs, expected)
    assert x_freqs[0] == 0 and torch.isclose(x_freqs[-1], torch.tensor(63.0))
    assert (b[:128, 1] == 0).all() and (b[128:, 0] == 0).all()  # axis-aligned


def test_snapshots_do_not_change_training():
    """Asking for snapshots (GIF) must give exactly the same run as a normal run."""
    from ffrepro import train_one
    img = np.random.default_rng(0).random((64, 64, 3)).astype(np.float32)
    s = make_splits(img)
    a = train_one(s, "gaussian", 10.0, 1e-3, seed=0, iterations=20, verbose=False)
    b = train_one(s, "gaussian", 10.0, 1e-3, seed=0, iterations=20, verbose=False, snapshot_iters=(0, 5, 20))
    assert a["test_psnr"] == b["test_psnr"] and a["train_psnr"] == b["train_psnr"]
    assert sorted(b["snapshots"]) == [0, 5, 20] and a["snapshots"] == {}
    assert np.allclose(b["snapshots"][20], b["recon"])


def test_jax_init_matches_glorot_normal():
    """--init jax: weights std sqrt(2/(fan_in+fan_out)), truncated at 2 std; biases std 0.01."""
    torch.manual_seed(0)
    m = FourierFeatureMLP(InputMapping("gaussian", num_freqs=256), init="jax")
    first = m.net[0]  # 512 -> 256
    target = math.sqrt(2.0 / (512 + 256))
    assert abs(first.weight.std().item() / target - 1) < 0.02
    assert first.weight.abs().max().item() <= 2 * target / 0.8796 + 1e-6
    assert abs(first.bias.std().item() / 0.01 - 1) < 0.15
    # PyTorch's default is much smaller for this layer: std 1/sqrt(3 * fan_in)
    torch_default = FourierFeatureMLP(InputMapping("gaussian", num_freqs=256)).net[0].weight.std().item()
    assert torch_default < 0.6 * target
