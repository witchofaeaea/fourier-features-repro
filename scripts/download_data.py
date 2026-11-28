"""Download the paper's 2D image datasets and export them as PNG files.

The authors share the exact images used for Table 3 as two .npz files on
Google Drive (official repo: github.com/tancik/fourier-feature-networks,
Experiments/2d_image_regression.ipynb). Each file has two arrays:
  train_data -> images the authors used for the sigma grid search
  test_data  -> images the Table 3 numbers are computed on
Both have shape (N, 512, 512, 3) with pixel values in 0..255.

The PNGs are written so that the existing pipeline works unchanged
(run_experiments.py --image data/images/div2k_test_00.png ...), and so that
we can look at the images and choose which ones to use. overview_<name>.png
shows all exported images with their index.

python scripts/download_data.py                      # both datasets, test split
python scripts/download_data.py --dataset div2k      # only natural images
python scripts/download_data.py --split train test   # also export grid-search images
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Google Drive file ids, copied from the official notebook.
DRIVE_IDS = {
    "div2k": "1TtwlEDArhOMoH18aUyjIMSZ3WODFmUab",  # data_div2k.npz   (natural images)
    "text": "1V-RQJcMuk9GD4JCUn70o7nwQE0hEzHoT",   # data_2d_text.npz (text images)
}
FILENAMES = {"div2k": "data_div2k.npz", "text": "data_2d_text.npz"}


def download(name: str, out_dir: Path) -> Path:
    """Download the .npz once; later calls reuse the local file."""
    path = out_dir / FILENAMES[name]
    if path.exists():
        print(f"{path} exists, skipping download")
        return path
    import gdown  # imported here so the rest of the repo does not need gdown

    # gdown >= 5 removed the --id flag the official notebook uses; the Python API takes id=.
    gdown.download(id=DRIVE_IDS[name], output=str(path), quiet=False)
    if not path.exists():
        raise RuntimeError(
            f"Download of {FILENAMES[name]} failed. Google Drive sometimes blocks files that "
            f"many people download. Try again later or download it in a browser from "
            f"https://drive.google.com/uc?id={DRIVE_IDS[name]} and put it in {out_dir}/"
        )
    return path


def to_uint8(images: np.ndarray) -> np.ndarray:
    """Accept 0..255 or 0..1 arrays and return uint8, so PNG export is lossless for uint8 input."""
    if images.dtype == np.uint8:
        return images
    scale = 255.0 if images.max() <= 1.0 else 1.0
    return np.clip(np.round(images * scale), 0, 255).astype(np.uint8)


def save_overview(images: np.ndarray, path: Path, thumb: int = 128, cols: int = 8):
    """One PNG with all images as thumbnails and their index, for choosing images."""
    n = len(images)
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), "white")
    draw = ImageDraw.Draw(sheet)
    for i, img in enumerate(images):
        x, y = (i % cols) * thumb, (i // cols) * thumb
        sheet.paste(Image.fromarray(img).resize((thumb, thumb), Image.Resampling.LANCZOS), (x, y))
        draw.rectangle([x, y, x + 22, y + 14], fill="black")
        draw.text((x + 3, y + 2), f"{i:02d}", fill="white")
    sheet.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", nargs="+", default=["div2k", "text"], choices=list(DRIVE_IDS))
    p.add_argument("--split", nargs="+", default=["test"], choices=["train", "test"],
                   help="test = Table 3 images, train = sigma grid-search images")
    p.add_argument("--npz-dir", default="data", help="where the .npz files are stored")
    p.add_argument("--out", default="data/images", help="where the PNGs are written")
    a = p.parse_args()

    npz_dir, out_dir = Path(a.npz_dir), Path(a.out)
    npz_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in a.dataset:
        data = np.load(download(name, npz_dir))
        for split in a.split:
            images = to_uint8(data[f"{split}_data"])
            print(f"{name}/{split}: {images.shape[0]} images of size {images.shape[1:]}")
            for i, img in enumerate(images):
                Image.fromarray(img).save(out_dir / f"{name}_{split}_{i:02d}.png")
            overview = out_dir / f"overview_{name}_{split}.png"
            save_overview(images, overview)
            print(f"  -> {out_dir}/{name}_{split}_XX.png, overview: {overview}")


if __name__ == "__main__":
    main()
