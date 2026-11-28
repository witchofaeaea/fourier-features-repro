"""Training-progress animation: how each mapping's reconstruction sharpens over training.

Trains every mapping once on one image (paper lr and sigma) and stores the full
reconstruction at a few iterations. Writes
  figures/progress_<image>.gif   one frame per snapshot: target | none | basic | positional | gaussian
  figures/progress_<image>.png   the same frames stacked as rows (for the report / a static slide)

python scripts/make_progress.py --image data/images/div2k_test_01.png --dataset natural
python scripts/make_progress.py --image data/images/text_test_00.png --dataset text --crop 192
Takes about 4 runs x ~1 min on a T4.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ffrepro import PAPER_DEFAULTS, load_image, make_splits, train_one  # noqa: E402

LABELS = {"none": "No mapping", "basic": "Basic", "positional": "Positional enc.", "gaussian": "Gaussian RFF"}


def font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(-10 * np.log10(np.mean((a - b) ** 2)))


def to_tile(img: np.ndarray, crop: int, tile: int) -> Image.Image:
    """Center crop (zoom in on detail) and resize to tile x tile."""
    h = img.shape[0]
    c0 = (h - crop) // 2
    patch = np.clip(img[c0:c0 + crop, c0:c0 + crop], 0, 1)
    return Image.fromarray((patch * 255).astype(np.uint8)).resize((tile, tile), Image.Resampling.NEAREST)


def make_frame(target, recons: dict, it: int, crop: int, tile: int) -> Image.Image:
    """One row: target, then each mapping, with its name and full-image PSNR above it."""
    pad, head = 8, 44
    names = ["target"] + list(recons)
    frame = Image.new("RGB", (len(names) * (tile + pad) + pad, tile + head + pad), "white")
    draw = ImageDraw.Draw(frame)
    for k, name in enumerate(names):
        x = pad + k * (tile + pad)
        img = target if name == "target" else recons[name]
        frame.paste(to_tile(img, crop, tile), (x, head))
        draw.rectangle([x - 1, head - 1, x + tile, head + tile], outline=(200, 200, 200))  # white images need an edge
        title = "Target" if name == "target" else LABELS[name]
        sub = f"iteration {it}" if name == "target" else f"{psnr(img, target):.1f} dB"
        draw.text((x, 4), title, fill=(25, 25, 25), font=font(16))
        draw.text((x, 23), sub, fill=(102, 102, 102), font=font(14))
    return frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--dataset", choices=["natural", "text"], default="natural")
    p.add_argument("--mapping", nargs="+", default=["none", "basic", "positional", "gaussian"])
    p.add_argument("--iters", nargs="+", type=int, default=[0, 10, 25, 50, 100, 250, 500, 1000, 2000])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--crop", type=int, default=256, help="center crop size shown (512 = whole image)")
    p.add_argument("--tile", type=int, default=256, help="size of each panel in pixels")
    p.add_argument("--out", default="figures")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    img = load_image(a.image)
    splits = make_splits(img, device=device)
    defaults = PAPER_DEFAULTS[a.dataset]
    iterations = int(max(a.iters))

    snaps = {}  # mapping -> {iteration: reconstruction}
    for m in a.mapping:
        sigma = 0.0 if m in ("none", "basic") else defaults["sigma"][m]
        r = train_one(splits, m, sigma, defaults["lr"][m], a.seed, iterations=iterations,
                      device=device, verbose=False, snapshot_iters=tuple(a.iters))
        snaps[m] = r["snapshots"]
        print(f"{m}: test PSNR {r['test_psnr']:.2f} dB after {iterations} iterations")

    frames = [make_frame(img, {m: snaps[m][it] for m in a.mapping}, it, a.crop, a.tile) for it in a.iters]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    # Linger on the last frame so the final result can be read.
    durations = [700] * (len(frames) - 1) + [2500]
    frames[0].save(out / f"progress_{stem}.gif", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0)
    sheet = Image.new("RGB", (frames[0].width, frames[0].height * len(frames)), "white")
    for k, f in enumerate(frames):
        sheet.paste(f, (0, k * f.height))
    sheet.save(out / f"progress_{stem}.png")
    print(f"-> {out / f'progress_{stem}.gif'}, {out / f'progress_{stem}.png'}")


if __name__ == "__main__":
    main()
