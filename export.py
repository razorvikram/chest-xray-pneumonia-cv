"""Export the trained model for the browser demo and make the README figures.

    python export.py --model efficientnet_b0

Writes:
  docs/model.onnx        image -> (calibrated probabilities, 7x7 CAM); runs in onnxruntime-web
  docs/meta.json         thresholds, temperature and test metrics shown on the page
  docs/samples/*.png     test-set X-rays for one-click demo (incl. one the model gets wrong)
  figures/*.png          ROC curve, calibration plot, CAM gallery
Also checks that ONNX Runtime and PyTorch agree on 64 test images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cxr.data import LABELS, load_split, preprocess_uint8
from cxr.models import ExportWrapper, build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_b0")
    args = ap.parse_args()

    art = Path("artifacts") / args.model
    res = json.loads((art / "results.json").read_text())
    net = build(args.model, pretrained=False)
    net.load_state_dict(torch.load(art / "model.pt", map_location="cpu"))
    net.eval()
    wrapper = ExportWrapper(net, res["temperature"]).eval()

    docs = Path("docs"); (docs / "samples").mkdir(parents=True, exist_ok=True)
    figs = Path("figures"); figs.mkdir(exist_ok=True)

    dummy = torch.zeros(1, 1, 224, 224)
    torch.onnx.export(wrapper, dummy, docs / "model.onnx", input_names=["image"],
                      output_names=["probs", "cam"], opset_version=17, dynamo=False,
                      dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}, "cam": {0: "batch"}})

    # ---- parity check: ONNX Runtime vs PyTorch ----
    import onnxruntime as ort
    xte, yte = load_split("test")
    sess = ort.InferenceSession(str(docs / "model.onnx"), providers=["CPUExecutionProvider"])
    batch = np.concatenate([preprocess_uint8(im) for im in xte[:64]])
    p_onnx, cam_onnx = sess.run(None, {"image": batch})
    with torch.no_grad():
        p_t, cam_t = wrapper(torch.from_numpy(batch))
    max_dp = float(np.abs(p_onnx - p_t.numpy()).max())
    max_dc = float(np.abs(cam_onnx - cam_t.numpy()).max())
    print(f"ONNX parity: max |dprob| {max_dp:.2e}, max |dcam| {max_dc:.2e}")
    assert max_dp < 1e-4 and max_dc < 1e-3, "ONNX output differs from PyTorch"

    # ---- full test-set predictions (for figures and sample picking) ----
    probs, cams = [], []
    for i in range(0, len(xte), 64):
        b = np.concatenate([preprocess_uint8(im) for im in xte[i:i + 64]])
        p, c = sess.run(None, {"image": b})
        probs.append(p[:, 1]); cams.append(c)
    p1, cams = np.concatenate(probs), np.concatenate(cams)
    thr = res["test"]["at_val_sensitivity_0.95"]["threshold"]

    # Samples: 3 normal + 3 pneumonia classified correctly, plus 1 false positive (honest demo).
    from PIL import Image
    rng = np.random.default_rng(7)
    pred = (p1 >= thr).astype(int)
    picks = []
    for label in (0, 1):
        ok = np.where((yte == label) & (pred == label))[0]
        picks += [(int(i), "correct") for i in rng.choice(ok, 3, replace=False)]
    fp = np.where((yte == 0) & (pred == 1))[0]
    if len(fp):
        picks.append((int(rng.choice(fp)), "misclassified"))
    samples = []
    for i, kind in picks:
        name = f"test_{i:03d}_{LABELS[yte[i]]}.png"
        Image.fromarray(xte[i]).save(docs / "samples" / name)
        samples.append({"file": f"samples/{name}", "label": LABELS[yte[i]], "note": kind})

    t = res["test"]
    meta = {
        "model": args.model, "params": res["params"], "temperature": res["temperature"],
        "threshold_screening": thr, "threshold_note": "chosen on validation for >=95% sensitivity",
        "test_auc": t["auc"], "test_auc_95ci": t["auc_95ci"],
        "test_at_screening_threshold": {k: t["at_val_sensitivity_0.95"][k]
                                        for k in ("accuracy", "sensitivity", "specificity")},
        "samples": samples, "onnx_parity_max_abs_diff": max_dp,
        "dataset": "PneumoniaMNIST (MedMNIST v2, CC BY 4.0), 624 test images",
        "confusion_at_screening": t["at_val_sensitivity_0.95"]["confusion"],
        "ece_before": t["ece_before_temperature"], "ece_after": t["ece_after_temperature"],
        "models": [],
    }
    # Comparison of every trained model, for the demo page's table.
    for m in ("efficientnet_b0", "resnet18", "small_cnn"):
        f = Path("artifacts") / m / "results.json"
        if f.exists():
            r = json.loads(f.read_text()); s = r["test"]["at_val_sensitivity_0.95"]
            meta["models"].append({"model": m, "pretrained": r["pretrained"], "params": r["params"],
                                   "auc": r["test"]["auc"], "sensitivity": s["sensitivity"],
                                   "specificity": s["specificity"], "ece": r["test"]["ece_after_temperature"],
                                   "minutes": r["train_minutes"]})
    (docs / "meta.json").write_text(json.dumps(meta, indent=2))

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(yte, p1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].plot(fpr, tpr, lw=2, label=f"{args.model} (AUC {t['auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], "--", c="grey", lw=1)
    s = t["at_val_sensitivity_0.95"]
    ax[0].scatter([1 - s["specificity"]], [s["sensitivity"]], c="crimson", zorder=3,
                  label=f"screening threshold: sens {s['sensitivity']:.3f}, spec {s['specificity']:.3f}")
    ax[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC, test set (n=624)")
    ax[0].legend(loc="lower right", fontsize=8)
    frac, mean_p = calibration_curve(yte, p1, n_bins=10)
    edges = np.linspace(0, 1, 11)
    counts = np.histogram(p1, bins=edges)[0]
    counts = counts[counts > 0]  # calibration_curve drops empty bins too
    ax[1].scatter(mean_p, frac, s=20 + 300 * counts / counts.max(), alpha=.8, zorder=3,
                  label=f"after temperature scaling (ECE {t['ece_after_temperature']:.3f})\nmarker size = images in bin")
    for x, y, c in zip(mean_p, frac, counts):
        ax[1].annotate(f"n={c}", (x, y), textcoords="offset points", xytext=(6, -10), fontsize=7)
    ax[1].plot([0, 1], [0, 1], "--", c="grey", lw=1)
    ax[1].set(xlabel="Predicted P(pneumonia)", ylabel="Observed frequency", title="Calibration")
    ax[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "roc_calibration.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(2, len(picks), figsize=(2.2 * len(picks), 4.6))
    for j, (i, kind) in enumerate(picks):
        cam = torch.nn.functional.interpolate(torch.from_numpy(cams[i])[None, None], size=224,
                                              mode="bilinear", align_corners=False)[0, 0].numpy()
        axes[0, j].imshow(xte[i], cmap="gray"); axes[0, j].axis("off")
        axes[0, j].set_title(f"true: {LABELS[yte[i]]}", fontsize=8)
        axes[1, j].imshow(xte[i], cmap="gray"); axes[1, j].imshow(cam, cmap="jet", alpha=0.4)
        axes[1, j].axis("off"); axes[1, j].set_title(f"P(pneu) {p1[i]:.2f}" + ("  (wrong)" if kind != "correct" else ""), fontsize=8)
    fig.suptitle("Class activation maps: where the model looks for pneumonia", fontsize=10)
    fig.tight_layout(); fig.savefig(figs / "cam_gallery.png", dpi=130); plt.close(fig)
    import shutil
    (docs / "figures").mkdir(exist_ok=True)
    for f in ("roc_calibration.png", "cam_gallery.png"):
        shutil.copy(figs / f, docs / "figures" / f)
    print("exported", docs / "model.onnx", f"{(docs / 'model.onnx').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
