"""Figures for the slides and the report, made from the JSON/PNG results.

python scripts/make_figures.py --results results
Writes into figures/:
  table3_bars.png         our PSNR (held-out and full image) next to paper Table 3, per mapping
  recon_grid_natural.png  target vs. the 4 mappings on a few images (zoomed center crop)
  recon_grid_text.png
  sigma_sweep.png         Gaussian sigma vs. PSNR: underfitting -> overfitting (paper Fig. 9/10)
  sigma_recons_<img>.png  reconstructions for small / paper / large sigma
  curves_<img>.png        train and test PSNR during training, per mapping
Figures for data that does not exist yet are skipped with a message.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from aggregate import load_runs, summarize  # noqa: E402
from ffrepro import PAPER_DEFAULTS  # noqa: E402

MAPPINGS = ["none", "basic", "positional", "gaussian"]
LABELS = {"none": "No mapping", "basic": "Basic", "positional": "Positional enc.", "gaussian": "Gaussian RFF"}
# Categorical slots 1-4 of the validated default palette (fixed order, never cycled).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MAPPING_COLOR = dict(zip(MAPPINGS, SERIES))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DEFAULT_SUBSET = {"natural": ["div2k_test_01", "div2k_test_02", "div2k_test_03", "div2k_test_10"],
                  "text": ["text_test_00", "text_test_03", "text_test_04", "text_test_09"]}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "axes.titleweight": "bold",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "legend.labelcolor": TEXT,
})


def sigma_of(mapping: str, dataset: str) -> float:
    return PAPER_DEFAULTS[dataset]["sigma"].get(mapping, 0.0)


def run_png(results: Path, image: str, mapping: str, sigma: float, seed: int = 0) -> Path:
    return results / image / f"{mapping}_s{sigma:g}_seed{seed}.png"


def load_json_runs(results: Path):
    runs = []
    for f in results.glob("*/*.json"):
        r = json.loads(f.read_text())
        if r.get("init", "torch") != "torch":  # figures show the main (PyTorch init) results
            continue
        r.setdefault("image", f.parent.name + ".png")
        r.setdefault("dataset", "text" if r["image"].startswith("text") else "natural")
        runs.append(r)
    return runs


def label_line_ends(ax, ends, x_frac: float = 1.02, log_x: bool = False):
    """Text labels at the right end of lines, pushed apart vertically so they never overlap.
    ends: list of (x_last, y_last, label)."""
    lo, hi = ax.get_ylim()
    gap = 0.06 * (hi - lo)
    placed: list[float] = []
    for x, y, label in sorted(ends, key=lambda e: e[1]):
        y_text = max(y, placed[-1] + gap) if placed else y
        placed.append(y_text)
        ax.annotate(label, (x, y), xytext=(x * (x_frac ** (6 if log_x else 1)), y_text), textcoords="data",
                    va="center", fontsize=8, color=TEXT, annotation_clip=False)


def crop(img: np.ndarray, size: int) -> np.ndarray:
    c0 = (img.shape[0] - size) // 2
    return img[c0:c0 + size, c0:c0 + size]


def read(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr(a, b) -> float:
    return float(-10 * np.log10(np.mean((a - b) ** 2)))


def labeled_bars(ax, pos, vals, errs, width, color, label, fontsize=8):
    """Bars with std error bars and the value written inside each bar (readable without color)."""
    ax.bar(pos, vals, width, color=color, label=label, edgecolor="white", linewidth=1)
    ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor="#555555", elinewidth=0.8, capsize=2)
    for px, v in zip(pos, vals):
        ax.text(px, 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=fontsize, color="white",
                fontweight="bold", rotation=90)


# 1. Our numbers next to the paper's Table 3 ---------------------------------------------------
def table3_bars(results: Path, out: Path):
    rows = [r for r in summarize(load_runs(results, "_test_")) if not np.isnan(r["paper_mean"])]
    datasets = [d for d in ("natural", "text") if any(r["dataset"] == d for r in rows)]
    if not datasets:
        print("skip table3_bars: no Table 3 results yet")
        return
    series = [("test_psnr", "Ours, held-out pixels", SERIES[0]),
              ("full_psnr", "Ours, full image", SERIES[1]),
              ("paper", "Paper (Table 3)", SERIES[2])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 3.8), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], datasets):
        by_m = {r["mapping"]: r for r in rows if r["dataset"] == d}
        ms = [m for m in MAPPINGS if m in by_m]
        x = np.arange(len(ms))
        w = 0.26
        for k, (key, label, color) in enumerate(series):
            mean = [by_m[m]["paper_mean" if key == "paper" else f"{key}_mean"] for m in ms]
            err = [by_m[m]["paper_std" if key == "paper" else f"{key}_std_images"] for m in ms]
            labeled_bars(ax, x + (k - 1) * (w + 0.02), mean, err, w, color, label, fontsize=7)
        n = by_m[ms[0]]["n_images"]
        ax.set_title(f"{d.capitalize()} images (n = {n})", loc="left")
        ax.set_xticks(x, [LABELS[m] for m in ms])
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("PSNR (dB)")
    axes[0][0].legend(loc="upper left", fontsize=8)
    fig.text(0.0, -0.04, "Error bars: std over images (as in the paper). Seed 0 per image.", color=TEXT2, fontsize=8)
    fig.savefig(out / "table3_bars.png")
    plt.close(fig)
    print(f"-> {out / 'table3_bars.png'}")


# 1b. PyTorch init vs. the official code's (JAX/Glorot) init -----------------------------------
def init_bars_from_rows(torch_rows: list, jax_rows: list, out: Path):
    """Positional and Gaussian, both inits next to the paper. rows: aggregate.summarize() output."""
    ms = ["positional", "gaussian"]

    def by_key(rows: list) -> dict:  # (dataset, mapping) -> row, only rows at the paper's sigma
        return {(row["dataset"], row["mapping"]): row for row in rows if not np.isnan(row["paper_mean"])}

    tr, jx = by_key(torch_rows), by_key(jax_rows)
    datasets = [d for d in ("natural", "text") if all((d, mp) in tr and (d, mp) in jx for mp in ms)]
    if not datasets:
        print("skip init_bars: need test-image results with both --init torch and --init jax")
        return
    series = [("PyTorch default init", SERIES[0], tr, "test_psnr_mean", "test_psnr_std_images"),
              ("JAX (Glorot) init, as in official code", SERIES[1], jx, "test_psnr_mean", "test_psnr_std_images"),
              ("Paper (Table 3)", SERIES[2], jx, "paper_mean", "paper_std")]
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 3.8), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], datasets):
        x = np.arange(len(ms))
        w = 0.26
        for k, (label, color, table, mean_key, std_key) in enumerate(series):
            vals = [table[(d, mp)][mean_key] for mp in ms]
            errs = [table[(d, mp)][std_key] for mp in ms]
            labeled_bars(ax, x + (k - 1) * (w + 0.02), vals, errs, w, color, label)
        ax.set_title(f"{d.capitalize()} images (n = {jx[(d, 'gaussian')]['n_images']})", loc="left")
        ax.set_xticks(x, [LABELS[mp] for mp in ms])
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("Test PSNR (dB), held-out pixels")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.02, 1, 0.88))
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.0, -0.02, "Error bars: std over images. Seed 0. Only the weight initialization differs.",
             color=TEXT2, fontsize=8)
    fig.savefig(out / "init_bars.png")
    plt.close(fig)
    print(f"-> {out / 'init_bars.png'}")


def init_bars(results: Path, out: Path):
    torch_rows = summarize(load_runs(results, "_test_", "torch"))
    jax_rows = summarize(load_runs(results, "_test_", "jax"))
    init_bars_from_rows(torch_rows, jax_rows, out)


# 2. Reconstruction grid -----------------------------------------------------------------------
def recon_grid(results: Path, images_dir: Path, out: Path, dataset: str, images: list, crop_size: int):
    images = [i for i in images if all(run_png(results, i, m, sigma_of(m, dataset)).exists() for m in MAPPINGS)]
    if not images:
        print(f"skip recon_grid_{dataset}: no reconstructions yet")
        return
    cols = ["target"] + MAPPINGS
    fig, axes = plt.subplots(len(images), len(cols), figsize=(2.1 * len(cols), 2.25 * len(images)), squeeze=False)
    for i, stem in enumerate(images):
        target = read(images_dir / f"{stem}.png")
        for j, c in enumerate(cols):
            ax = axes[i][j]
            img = target if c == "target" else read(run_png(results, stem, c, sigma_of(c, dataset)))
            ax.imshow(crop(img, crop_size), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color("#cccccc")
            if i == 0:
                ax.set_title("Target" if c == "target" else LABELS[c], fontsize=10)
            if c != "target":
                ax.set_xlabel(f"{psnr(img, target):.1f} dB", color=TEXT2, fontsize=9)
            elif crop_size < img.shape[0]:
                ax.set_xlabel(stem, color=TEXT2, fontsize=8)
    note = f"center {crop_size}x{crop_size} crop of 512x512, " if crop_size < 512 else ""
    fig.text(0.0, 0.0, f"{note}PSNR on the full image, seed 0", color=TEXT2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"recon_grid_{dataset}.png")
    plt.close(fig)
    print(f"-> {out / f'recon_grid_{dataset}.png'}")


# 3. Sigma sweep -------------------------------------------------------------------------------
def sweep_images(runs):
    """Images that have Gaussian runs for at least 3 different sigmas."""
    sigmas = defaultdict(set)
    for r in runs:
        if r["mapping"] == "gaussian":
            sigmas[(r["dataset"], r["image"])].add(r["sigma"])
    return sorted(k for k, v in sigmas.items() if len(v) >= 3)


def sigma_sweep(runs, out: Path):
    found = sweep_images(runs)
    if not found:
        print("skip sigma_sweep: no sigma sweep yet")
        return
    fig, axes = plt.subplots(1, len(found), figsize=(5.2 * len(found), 3.6), squeeze=False)
    metrics = [("train_psnr", "Train (seen pixels)", SERIES[0], "--"),
               ("full_psnr", "Full image", SERIES[1], ":"),
               ("test_psnr", "Test (held-out pixels)", SERIES[2], "-")]
    for ax, (d, image) in zip(axes[0], found):
        rs = [r for r in runs if r["mapping"] == "gaussian" and r["image"] == image]
        sig: list[float] = sorted({float(r["sigma"]) for r in rs})
        ends: list[tuple] = []
        for key, label, color, ls in metrics:
            vals = [[r[key] for r in rs if r["sigma"] == s and key in r] for s in sig]
            mean = np.array([np.mean(v) for v in vals])
            sd = np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in vals])
            ax.fill_between(sig, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)
            ax.plot(sig, mean, ls, color=color, lw=2, marker="o", ms=4, label=label)
            ends.append((sig[-1], float(mean[-1]), label.split(" (")[0]))
        label_line_ends(ax, ends, log_x=True)
        best = sig[int(np.argmax([np.mean([r["test_psnr"] for r in rs if r["sigma"] == s]) for s in sig]))]
        ps = PAPER_DEFAULTS[d]["sigma"]["gaussian"]
        ax.axvline(ps, color="#999999", lw=1, ls="--")
        ax.text(ps, ax.get_ylim()[1], f" paper σ = {ps:g}", color=TEXT2, fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_xticks(sig, [f"{s:g}" for s in sig])
        ax.minorticks_off()
        ax.grid(True, axis="both")
        n_seeds = min(sum(1 for r in rs if r["sigma"] == s) for s in sig)
        ax.set_title(f"{d.capitalize()} ({Path(image).stem}), best test σ = {best:g}", loc="left")
        ax.set_xlabel(f"Gaussian scale σ   (band: ± std over {n_seeds} seeds)")
        ax.set_ylabel("PSNR (dB)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out / "sigma_sweep.png")
    plt.close(fig)
    print(f"-> {out / 'sigma_sweep.png'}")


def sigma_recons(runs, results: Path, images_dir: Path, out: Path, crop_size: int):
    for d, image in sweep_images(runs):
        stem = Path(image).stem
        sig: list[float] = sorted({float(r["sigma"]) for r in runs
                                   if r["mapping"] == "gaussian" and r["image"] == image})
        ps = PAPER_DEFAULTS[d]["sigma"]["gaussian"]
        show = [s for s in (sig[0], ps, sig[-1]) if run_png(results, stem, "gaussian", s).exists()]
        if len(show) < 2:
            continue
        target = read(images_dir / f"{stem}.png")
        fig, axes = plt.subplots(1, len(show) + 1, figsize=(2.4 * (len(show) + 1), 2.7))
        verdict = {sig[0]: "smallest σ tried", ps: "paper's σ", sig[-1]: "largest σ tried"}
        panels = [("Target", target, "")]
        for sg in show:
            img = read(run_png(results, stem, "gaussian", sg))
            panels.append((f"σ = {sg:g}", img, f"{verdict.get(sg, '')}\n{psnr(img, target):.1f} dB"))
        for ax, (title, img, label) in zip(axes, panels):
            ax.imshow(crop(img, crop_size), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel(label, color=TEXT2, fontsize=8)
            for sp in ax.spines.values():  # white text images need a visible edge
                sp.set_visible(True)
                sp.set_color("#cccccc")
        fig.tight_layout()
        fig.savefig(out / f"sigma_recons_{stem}.png")
        plt.close(fig)
        print(f"-> {out / f'sigma_recons_{stem}.png'}")


# 4. Training curves ---------------------------------------------------------------------------
def curves(runs, out: Path, images: list):
    for stem in images:
        rs = {r["mapping"]: r for r in runs if Path(r["image"]).stem == stem and r["seed"] == 0
              and r["sigma"] == sigma_of(r["mapping"], r["dataset"])}
        if len(rs) < 2:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ms = [m for m in MAPPINGS if m in rs]
        for m in ms:
            c = rs[m]["curve"]
            ax.plot(c["iter"], c["train_psnr"], "--", color=MAPPING_COLOR[m], lw=1.2, alpha=0.8)
            ax.plot(c["iter"], c["test_psnr"], "-", color=MAPPING_COLOR[m], lw=2, label=LABELS[m])
        label_line_ends(ax, [(rs[m]["curve"]["iter"][-1], rs[m]["curve"]["test_psnr"][-1], LABELS[m]) for m in ms])
        ax.set_title(f"Training curves, {stem}", loc="left")
        ax.set_xlabel("iteration")
        ax.set_ylabel("PSNR (dB)")
        handles, labels = ax.get_legend_handles_labels()
        handles += [plt.Line2D([], [], color=TEXT2, lw=2), plt.Line2D([], [], color=TEXT2, lw=1.2, ls="--")]
        labels += ["test (held-out)", "train"]
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
        fig.savefig(out / f"curves_{stem}.png")
        plt.close(fig)
        print(f"-> {out / f'curves_{stem}.png'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--images-dir", default="data/images")
    p.add_argument("--out", default="figures")
    p.add_argument("--crop", type=int, default=256, help="center crop shown in image grids (512 = whole image)")
    p.add_argument("--natural", nargs="+", default=DEFAULT_SUBSET["natural"], help="images in the natural grid")
    p.add_argument("--text", nargs="+", default=DEFAULT_SUBSET["text"], help="images in the text grid")
    a = p.parse_args()

    results, images_dir, out = Path(a.results), Path(a.images_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_json_runs(results)
    if not runs:
        print(f"no results in {results}/")
        return
    table3_bars(results, out)
    init_bars(results, out)
    recon_grid(results, images_dir, out, "natural", a.natural, a.crop)
    recon_grid(results, images_dir, out, "text", a.text, a.crop)
    sigma_sweep(runs, out)
    sigma_recons(runs, results, images_dir, out, a.crop)
    curves(runs, out, [a.natural[0], a.text[0]])


if __name__ == "__main__":
    main()
