"""One training run = one (image, mapping, sigma, seed) configuration."""
import random
import time

import numpy as np
import torch

from .mappings import InputMapping
from .metrics import mse, psnr
from .model import FourierFeatureMLP

# Settings from the paper, Appendix E.1 (2D image task).
PAPER_DEFAULTS = {
    "natural": {
        "lr": {"none": 1e-2, "basic": 1e-2, "positional": 1e-3, "gaussian": 1e-3},
        "sigma": {"positional": 6.0, "gaussian": 10.0},
    },
    "text": {
        "lr": {"none": 1e-3, "basic": 1e-3, "positional": 1e-3, "gaussian": 1e-3},
        "sigma": {"positional": 5.0, "gaussian": 14.0},
    },
}
# Paper Table 3 (Appendix E.1): PSNR mean and std over 16 test images.
PAPER_TABLE3 = {
    "natural": {"none": (19.32, 2.48), "basic": (21.71, 2.71), "positional": (24.95, 3.72), "gaussian": (25.57, 4.19)},
    "text": {"none": (18.40, 2.23), "basic": (20.48, 1.96), "positional": (27.57, 3.07), "gaussian": (30.47, 2.11)},
}
ITERATIONS = 2000
NUM_FREQS = 256


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one(splits: dict, mapping: str, sigma: float, lr: float, seed: int,
              iterations: int = ITERATIONS, num_freqs: int = NUM_FREQS,
              log_every: int = 25, device: str = "cpu", verbose: bool = True,
              snapshot_iters: tuple = (), init: str = "torch") -> dict:
    """Full-batch training with Adam and L2 loss. Returns metrics, curves and the full reconstruction.

    snapshot_iters: iterations at which to also store the full reconstruction (for the
    training-progress GIF). Empty by default, so normal runs are unchanged.
    """
    set_seed(seed)
    gamma = InputMapping(mapping, in_dim=2, num_freqs=num_freqs, sigma=sigma, seed=seed)
    model = FourierFeatureMLP(gamma, init=init).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)

    x_tr, y_tr = splits["train"]
    x_te, y_te = splits["test"]
    curve = {"iter": [], "train_psnr": [], "test_psnr": []}

    s = splits["size"]
    x_all, y_all = splits["full"]
    snapshots = {}

    def full_recon():
        with torch.no_grad():
            return model(x_all).reshape(s, s, 3).cpu().numpy()

    if 0 in snapshot_iters:
        snapshots[0] = full_recon()

    t0 = time.time()
    for it in range(1, iterations + 1):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((model(x_tr) - y_tr) ** 2)
        loss.backward()
        opt.step()
        if it % log_every == 0 or it == iterations:
            with torch.no_grad():
                curve["iter"].append(it)
                curve["train_psnr"].append(psnr(model(x_tr), y_tr))
                curve["test_psnr"].append(psnr(model(x_te), y_te))
            if verbose and (it % 100 == 0 or it == iterations):
                print(f"  [{mapping} seed={seed}] iter {it}/{iterations}  "
                      f"train {curve['train_psnr'][-1]:.2f} dB  test {curve['test_psnr'][-1]:.2f} dB  "
                      f"({time.time() - t0:.0f}s)", flush=True)
        if it in snapshot_iters:
            snapshots[it] = full_recon()

    with torch.no_grad():
        p_tr, p_te = model(x_tr), model(x_te)
        p_all = model(x_all)
        recon = p_all.reshape(s, s, 3).cpu().numpy()

    return {
        "mapping": mapping, "sigma": sigma, "lr": lr, "seed": seed, "init": init,
        "iterations": iterations, "num_freqs": num_freqs,
        "train_mse": mse(p_tr, y_tr), "test_mse": mse(p_te, y_te),
        "train_psnr": psnr(p_tr, y_tr), "test_psnr": psnr(p_te, y_te),
        # Full 512x512 image (1/4 of its pixels are training pixels). This is what the
        # official notebook reports for Table 3; test_psnr is the held-out offset grid only.
        "full_mse": mse(p_all, y_all), "full_psnr": psnr(p_all, y_all),
        "seconds": round(time.time() - t0, 2),
        "curve": curve,
        "recon": recon,  # (H, W, 3) numpy, not saved to JSON
        "snapshots": snapshots,  # {iteration: (H, W, 3) numpy}, not saved to JSON
    }
