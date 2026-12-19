"""Fast CPU tests: no dataset download, no GPU. Models run with random weights."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr.data import preprocess_uint8  # noqa: E402
from cxr.metrics import at_threshold, auc_with_ci, ece, fit_temperature, threshold_for_sensitivity  # noqa: E402
from cxr.models import ExportWrapper, build  # noqa: E402


@pytest.mark.parametrize("name", ["small_cnn", "resnet18", "efficientnet_b0"])
def test_models_take_one_channel_and_return_normalised_cam(name):
    net = build(name, pretrained=False).eval()
    x = torch.randn(2, 1, 224, 224)
    with torch.no_grad():
        logits, cam = net.forward_with_cam(x)
        assert torch.allclose(net(x), logits, atol=1e-5)  # CAM path = classification path
    assert logits.shape == (2, 2)
    assert cam.ndim == 3 and cam.shape[0] == 2
    assert float(cam.min()) >= 0 and float(cam.amax(dim=(1, 2)).max()) <= 1 + 1e-5


def test_export_wrapper_applies_temperature():
    net = build("small_cnn", pretrained=False).eval()
    x = torch.randn(3, 1, 224, 224)
    with torch.no_grad():
        p1, _ = ExportWrapper(net, 1.0)(x)
        p3, _ = ExportWrapper(net, 3.0)(x)
    assert torch.allclose(p1.sum(1), torch.ones(3), atol=1e-5)
    # Higher temperature pulls probabilities towards 0.5 without changing the predicted class.
    assert (p3[:, 1] - 0.5).abs().le((p1[:, 1] - 0.5).abs() + 1e-6).all()
    assert torch.equal(p1.argmax(1), p3.argmax(1))


def test_onnx_export_matches_pytorch(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    net = build("small_cnn", pretrained=False).eval()
    w = ExportWrapper(net, 1.7).eval()
    path = tmp_path / "m.onnx"
    torch.onnx.export(w, torch.zeros(1, 1, 224, 224), path, input_names=["image"],
                      output_names=["probs", "cam"], opset_version=17, dynamo=False,
                      dynamic_axes={"image": {0: "batch"}})
    img = (np.random.default_rng(0).random((224, 224)) * 255).astype(np.uint8)
    x = preprocess_uint8(img)
    p_onnx, cam_onnx = ort.InferenceSession(str(path)).run(None, {"image": x})
    with torch.no_grad():
        p_t, cam_t = w(torch.from_numpy(x))
    assert np.abs(p_onnx - p_t.numpy()).max() < 1e-4
    assert np.abs(cam_onnx - cam_t.numpy()).max() < 1e-3


def test_threshold_for_sensitivity_reaches_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 500), 0, 1)
    thr = threshold_for_sensitivity(y, p, 0.95)
    assert at_threshold(y, p, thr)["sensitivity"] >= 0.95


def test_auc_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    auc, lo, hi = auc_with_ci(y, p, n_boot=200)
    assert lo <= auc <= hi


def test_ece_and_temperature_scaling():
    y = np.array([0, 1] * 200)
    assert ece(y, y.astype(float)) == 0.0
    # Over-confident logits (scaled x5): temperature scaling should find T > 1.
    rng = np.random.default_rng(2)
    base = np.stack([-(y - 0.5) * 2, (y - 0.5) * 2], 1) + rng.normal(0, 1.5, (400, 2))
    assert fit_temperature(base * 5, y) > 2.0
