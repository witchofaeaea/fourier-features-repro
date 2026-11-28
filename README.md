# Fourier Features — Reproduction (CMP4509 Term Project)

Reproduction of the 2D image regression results of
**Tancik et al., "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains", NeurIPS 2020** ([arXiv:2006.10739](https://arxiv.org/abs/2006.10739)) in PyTorch.

Team: _name 1, name 2, name 3_

## Claims we test

1. A coordinate MLP with no input mapping fits only low frequencies (blurry output). Fourier feature mappings fix this, and Gaussian RFF performs best (paper Table 3).
2. The scale σ of the Gaussian features controls underfitting (σ too small → oversmoothed) vs. overfitting (σ too large → noisy) (paper Fig. 9, 10).

## Setup (paper Appendix E.1)

| | |
|---|---|
| Image | 512×512, train = 256×256 grid `img[0::2,0::2]`, test = offset grid `img[1::2,1::2]` |
| Coordinates | normalized to [0, 1)² |
| Model | MLP, 4 linear layers, 256 channels, ReLU, sigmoid output |
| Mappings | none, basic, positional (axis-aligned, frequencies 2^linspace(0, σ, 128) − 1, as in the official code), Gaussian (B ~ N(0, σ²)), 256 frequencies |
| Training | full batch, Adam (β=(0.9, 0.999), ε=1e-8), L2 loss, 2000 iterations |
| LR (natural) | 1e-3 Gaussian/positional, 1e-2 none/basic |
| LR (text) | 1e-3 for all |
| σ | natural: σ_g = 10, σ_p = 6 · text: σ_g = 14, σ_p = 5 |

## Repository layout

```
ffrepro/          model, mappings, data, metrics, training loop
scripts/          download_data.py, run_experiments.py, aggregate.py, make_figures.py, make_progress.py, make_text_image.py
notebooks/        reproduce.ipynb (runs top to bottom on Colab / Kaggle)
data/images/      target images (committed)
results/          generated, not committed
tests/            sanity checks (pytest)
```

## Run locally (PyCharm)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python scripts/make_text_image.py --out data/images/text.png
python scripts/run_experiments.py --image data/images/text.png --dataset text --seeds 0 --iterations 200   # quick smoke test
```

## Experiments

```bash
# 0. Data: the paper's own 16 + 16 test images (Google Drive, ~50 MB)
python scripts/download_data.py

# Exp 1a: Table 3, all 4 mappings on all 16 test images, 1 seed (std over images, like the paper)
python scripts/run_experiments.py --dataset natural --seeds 0 --image data/images/div2k_test_*.png
python scripts/run_experiments.py --dataset text    --seeds 0 --image data/images/text_test_*.png

# Exp 1b: seed variance, seeds 1 and 2 on 4 images per dataset (seed 0 comes from Exp 1a)
python scripts/run_experiments.py --dataset natural --seeds 1 2 --image \
    data/images/div2k_test_01.png data/images/div2k_test_02.png data/images/div2k_test_03.png data/images/div2k_test_10.png
python scripts/run_experiments.py --dataset text --seeds 1 2 --image \
    data/images/text_test_00.png data/images/text_test_03.png data/images/text_test_04.png data/images/text_test_09.png

# Exp 2: sigma sweep for Gaussian RFF (Fig. 9 / 10), 1 image per dataset, 3 seeds
python scripts/run_experiments.py --dataset natural --image data/images/div2k_test_01.png \
    --mapping gaussian --sigma 1 2 4 8 10 14 20 32 64 128 --seeds 0 1 2
python scripts/run_experiments.py --dataset text --image data/images/text_test_00.png \
    --mapping gaussian --sigma 1 2 4 8 10 14 20 32 64 128 --seeds 0 1 2

# Table next to the paper's numbers -> results/table3.csv
python scripts/aggregate.py --images-like _test_

# Extra: same runs with the official code's weight init (Glorot normal, as in JAX stax)
python scripts/run_experiments.py --dataset text --mapping positional gaussian --seeds 0 --init jax \
    --image data/images/text_test_00.png data/images/text_test_03.png data/images/text_test_04.png data/images/text_test_09.png
python scripts/aggregate.py --init jax

# Figures for the slides / report -> figures/
python scripts/make_figures.py --results results
python scripts/make_progress.py --image data/images/div2k_test_01.png --dataset natural   # training GIF
```

Each run saves a JSON (metrics + PSNR curve) in `results/<image>/`; `summary.csv` there holds mean ± std over seeds of `test_psnr` (held-out offset grid), `full_psnr` (full 512×512 image) and `train_psnr`. `aggregate.py` averages the seeds of each image, then reports mean ± std **over images** (comparable with the paper) and the average std **over seeds**. Existing runs are skipped, so an interrupted session can be resumed.

## Differences from the paper

- The paper reports mean ± std over **16 test images** (sigma tuned on 16 other images). We use the same 16 test images (downloaded with `scripts/download_data.py`) and additionally report mean ± std over **seeds** on a subset, as required by the course.
- Positional encoding: the paper defines it three slightly different ways. Section 6 (Experiments) writes σ^(j/m); Table 2 (referenced by Appendix E.1) uses `2^(σ_p·X)`, X ∈ linspace(0, 1) (frequencies 1 … 2^σ); the official 2D notebook uses `2^linspace(0, σ, m) − 1` (frequencies 0 … 2^σ − 1). We follow the official code.
- Test metric: Appendix E.1 says the test set is the offset 256×256 grid, but the official notebook computes the Table 3 numbers on the full 512×512 image (a quarter of which are training pixels). We report both: `test_psnr` (offset grid, as the paper text says) and `full_psnr` (full image, as the official code does).
- Learning rates follow Appendix E.1 (natural: 1e-2 for none/basic, 1e-3 otherwise; text: 1e-3 for all). The official notebook's default is 1e-3 for every method.
- Weight initialization: not stated in the paper. The official code uses JAX `stax.Dense` (Glorot normal weights, N(0, 0.01²) biases); our main results use PyTorch's default `nn.Linear` init, whose weights are about half as large for a 512→256 layer. `--init jax` reproduces the official init; runs with it are saved as `*_jaxinit.json` and summarized separately (`aggregate.py --init jax`).
- _(add every other change here)_
