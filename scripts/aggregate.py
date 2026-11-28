"""Combine per-image results into one table that can be compared with paper Table 3.

run_experiments.py writes results/<image>/<mapping>_s<sigma>_seed<seed>.json.
This script reads all of them and, for every (dataset, mapping, sigma):

  1. averages the seeds of each image          -> one number per image
  2. takes mean and std of those over images   -> comparable with the paper,
                                                  whose std is over 16 images
  3. reports the average seed std per image    -> how much a run depends on the seed
                                                  (the course asks for this)

python scripts/aggregate.py                       # all results
python scripts/aggregate.py --images-like _test_  # only the 16 Table 3 test images
python scripts/aggregate.py --init jax            # only runs with the JAX-style init
Output: results/table3.csv
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ffrepro import PAPER_DEFAULTS, PAPER_TABLE3  # noqa: E402

METRICS = ("test_psnr", "full_psnr", "train_psnr")


def guess_dataset(r: dict) -> str:
    """JSONs written before the 'dataset' field existed: infer it from the image name."""
    if "dataset" in r:
        return r["dataset"]
    return "text" if r.get("image", "").startswith("text") else "natural"


def std(x) -> float:
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def load_runs(results_dir: Path, images_like: str, init: str = "torch"):
    """{(dataset, mapping, sigma): {image: [run, run, ...]}}, only runs with the given weight init."""
    groups = defaultdict(lambda: defaultdict(list))
    for f in sorted(results_dir.glob("*/*.json")):
        r = json.loads(f.read_text())
        image = r.get("image", f.parent.name)
        if images_like and images_like not in image:
            continue
        if r.get("init", "torch") != init:  # runs made before --init existed used the PyTorch default
            continue
        groups[(guess_dataset(r), r["mapping"], r["sigma"])][image].append(r)
    return groups


def summarize(groups) -> list:
    rows = []
    for (dataset, mapping, sigma), per_image in sorted(groups.items(), key=lambda kv: kv[0]):
        row = {"dataset": dataset, "mapping": mapping, "sigma": sigma, "n_images": len(per_image),
               "n_seeds_min": min(len(runs) for runs in per_image.values())}
        for m in METRICS:
            image_means, seed_stds = [], []
            for runs in per_image.values():
                vals = [r[m] for r in runs if m in r]
                if vals:
                    image_means.append(np.mean(vals))
                    seed_stds.append(std(vals))
            row[f"{m}_mean"] = round(float(np.mean(image_means)), 2) if image_means else float("nan")
            row[f"{m}_std_images"] = round(std(image_means), 2)
            row[f"{m}_std_seeds"] = round(float(np.mean(seed_stds)), 2) if seed_stds else float("nan")
        # The paper number only applies when sigma is the paper's chosen value.
        paper_sigma = PAPER_DEFAULTS[dataset]["sigma"].get(mapping, 0.0)
        paper = PAPER_TABLE3[dataset][mapping] if sigma == paper_sigma else (float("nan"), float("nan"))
        row["paper_mean"], row["paper_std"] = paper
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--images-like", default="", help="only use images whose name contains this text")
    p.add_argument("--init", choices=["torch", "jax"], default="torch", help="which weight init to summarize")
    p.add_argument("--out", default=None, help="CSV path (default: <results>/table3.csv, table3_jaxinit.csv)")
    a = p.parse_args()

    rows = summarize(load_runs(Path(a.results), a.images_like, a.init))
    if not rows:
        print(f"no results found in {a.results}/")
        return
    default_name = "table3.csv" if a.init == "torch" else "table3_jaxinit.csv"
    out = Path(a.out or Path(a.results) / default_name)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'dataset':<8} {'mapping':<11} {'sigma':>5} {'imgs':>4} {'seeds':>5} | "
          f"{'test (held-out)':>17} {'full image':>17} | {'paper':>13}  (± = std over images)")
    for r in rows:
        paper = "" if np.isnan(r["paper_mean"]) else f"{r['paper_mean']:.2f} ± {r['paper_std']:.2f}"
        print(f"{r['dataset']:<8} {r['mapping']:<11} {r['sigma']:>5g} {r['n_images']:>4} {r['n_seeds_min']:>5} | "
              f"{r['test_psnr_mean']:>8.2f} ± {r['test_psnr_std_images']:<5.2f} "
              f"{r['full_psnr_mean']:>8.2f} ± {r['full_psnr_std_images']:<5.2f} | {paper:>13}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
