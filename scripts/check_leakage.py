"""Leakage audit: are any test (or val) X-rays exact or near duplicates of training X-rays?

Each image is downsampled to 32x32, standardised, and compared with every training image by
correlation. Exact duplicates (byte-identical) and near duplicates (correlation >= 0.98) are
reported. A high test score is only credible if this comes back (close to) clean.

    python scripts/check_leakage.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr.data import load_split  # noqa: E402


def signature(imgs: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(imgs).float().unsqueeze(1)
    x = F.adaptive_avg_pool2d(x, 32).flatten(1)
    x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)
    return (x / np.sqrt(x.shape[1])).numpy()


def main(threshold: float = 0.98):
    tr, _ = load_split("train")
    report = {}
    sig_tr = signature(tr)
    hashes_tr = {hashlib.md5(im.tobytes()).hexdigest() for im in tr}
    for split in ("val", "test"):
        ims, _ = load_split(split)
        exact = sum(hashlib.md5(im.tobytes()).hexdigest() in hashes_tr for im in ims)
        corr = signature(ims) @ sig_tr.T
        best = corr.max(axis=1)
        report[split] = {
            "images": len(ims), "exact_duplicates_of_train": int(exact),
            f"near_duplicates_corr>={threshold}": int((best >= threshold).sum()),
            "max_correlation": round(float(best.max()), 4),
            "median_best_correlation": round(float(np.median(best)), 4),
        }
    print(json.dumps(report, indent=2))
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/leakage_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
