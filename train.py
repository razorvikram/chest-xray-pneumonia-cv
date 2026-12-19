"""Train a pneumonia classifier on PneumoniaMNIST (224 px) and evaluate it like a screening tool.

    python train.py --model efficientnet_b0
    python train.py --model resnet18
    python train.py --model small_cnn --no-pretrained     # from-scratch baseline

Model selection uses validation AUC only; the test set is touched once, at the end. Thresholds
and the calibration temperature are also fitted on validation data.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from cxr.data import load_split, make_loader
from cxr.metrics import (at_threshold, auc_with_ci, ece, fit_temperature, threshold_for_sensitivity,
                         threshold_youden)
from cxr.models import build


def seed_all(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def logits_of(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def softmax_p1(logits: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = logits / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_b0", choices=["resnet18", "efficientnet_b0", "small_cnn"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--sensitivity-target", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)

    xtr, ytr = load_split("train")
    xva, yva = load_split("val")
    xte, yte = load_split("test")
    dl_tr = make_loader(xtr, ytr, args.batch_size, train=True, seed=args.seed)
    dl_va = make_loader(xva, yva, 64, train=False)
    dl_te = make_loader(xte, yte, 64, train=False)

    model = build(args.model, pretrained=not args.no_pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # Pneumonia is ~74% of training images: weight classes inversely to frequency.
    counts = np.bincount(ytr, minlength=2)
    cw = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    run = None
    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment("pneumonia-cxr")
        run = mlflow.start_run(run_name=args.model + ("" if not args.no_pretrained else "-scratch"))
        mlflow.log_params({**vars(args), "params": n_params})

    best_auc, history, t0 = -1.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(x).float(), y, weight=cw, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        lv, yv = logits_of(model, dl_va, device)
        val_auc = roc_auc_score(yv, softmax_p1(lv))
        history.append({"epoch": epoch, "train_loss": round(tot / n, 4), "val_auc": round(val_auc, 4)})
        print(f"epoch {epoch:2d} loss {tot / n:.4f} val_auc {val_auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if run:
            mlflow.log_metrics({"train_loss": tot / n, "val_auc": val_auc}, step=epoch)
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), out / "model.pt")

    # ---- final evaluation with the best checkpoint ----
    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    lv, yv = logits_of(model, dl_va, device)
    lt, yt = logits_of(model, dl_te, device)
    temp = fit_temperature(lv, yv)
    pv, pt = softmax_p1(lv, temp), softmax_p1(lt, temp)
    thr_sens = threshold_for_sensitivity(yv, pv, args.sensitivity_target)
    thr_j = threshold_youden(yv, pv)
    auc, lo, hi = auc_with_ci(yt, pt)
    result = {
        "model": args.model, "pretrained": not args.no_pretrained, "params": n_params,
        "train_minutes": round((time.time() - t0) / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "best_val_auc": round(best_auc, 4), "temperature": round(temp, 4),
        "test": {
            "auc": round(auc, 4), "auc_95ci": [round(lo, 4), round(hi, 4)],
            "at_0.5": at_threshold(yt, pt, 0.5),
            f"at_val_sensitivity_{args.sensitivity_target}": at_threshold(yt, pt, thr_sens),
            "at_val_youden": at_threshold(yt, pt, thr_j),
            "ece_before_temperature": round(ece(yt, softmax_p1(lt)), 4),
            "ece_after_temperature": round(ece(yt, pt), 4),
        },
        "history": history,
        "n": {"train": len(ytr), "val": len(yva), "test": len(yte)},
    }
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["test"], indent=2))
    if run:
        flat = {"test_auc": auc, "test_ece_after": result["test"]["ece_after_temperature"],
                **{f"test_{k}": v for k, v in result["test"][f"at_val_sensitivity_{args.sensitivity_target}"].items()
                   if isinstance(v, float)}}
        mlflow.log_metrics(flat)
        mlflow.log_artifact(str(out / "results.json"))
        mlflow.end_run()


if __name__ == "__main__":
    main()
