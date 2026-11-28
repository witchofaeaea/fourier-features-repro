"""Coordinate-based MLP used for the 2D image task (paper Appendix E.1):
4 linear layers, 256 channels, ReLU, sigmoid output.

init="torch": PyTorch's default nn.Linear init (what we used for the main results).
init="jax":   the init of the official JAX/stax code, stax.Dense(W_init=glorot_normal(), b_init=normal()):
              weights truncated normal (at +-2 std) with std sqrt(2 / (fan_in + fan_out)), biases N(0, 0.01^2).
The paper does not state the init. It matters because the NTK, on which the paper's theory rests,
depends on it: PyTorch's default weights are about half as large for a 512 -> 256 layer.
"""
import math

import torch
import torch.nn as nn

from .mappings import InputMapping


class FourierFeatureMLP(nn.Module):
    def __init__(self, mapping: InputMapping, hidden: int = 256,
                 num_layers: int = 4, out_dim: int = 3, init: str = "torch"):
        super().__init__()
        self.mapping = mapping
        layers = []
        d = mapping.out_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers += [nn.Linear(d, out_dim), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)
        if init == "jax":
            for layer in self.net:
                if isinstance(layer, nn.Linear):
                    jax_init_(layer)
        elif init != "torch":
            raise ValueError(f"unknown init '{init}', choose 'torch' or 'jax'")

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return self.net(self.mapping(v))


# std of a standard normal truncated at +-2, as used by jax.nn.initializers.variance_scaling
_TRUNC_STD = 0.87962566103423978


def jax_init_(layer: nn.Linear):
    """In place: glorot_normal weights (truncated normal, fan_avg) and N(0, 0.01^2) biases, like stax.Dense."""
    fan_in, fan_out = layer.in_features, layer.out_features
    std = math.sqrt(2.0 / (fan_in + fan_out)) / _TRUNC_STD
    with torch.no_grad():
        nn.init.trunc_normal_(layer.weight, mean=0.0, std=std, a=-2 * std, b=2 * std)
        nn.init.normal_(layer.bias, mean=0.0, std=0.01)
