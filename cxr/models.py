"""Backbones adapted to 1-channel X-rays, plus a wrapper that also returns a class activation map.

For networks that end in global-average-pooling + one linear layer (ResNet, EfficientNet),
the CAM for class c is sum_k w_ck * A_k (feature maps A, classifier weights w). It is exact for
the last layer (Grad-CAM reduces to it there) and is just a matmul, so it can live inside the
exported ONNX graph and run in the browser.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def _first_conv_to_gray(conv: nn.Conv2d) -> nn.Conv2d:
    """Replace a 3-channel stem with a 1-channel one by summing the pretrained RGB filters,
    which keeps the ImageNet features' response to a grey image."""
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    bias=conv.bias is not None)
    with torch.no_grad():
        new.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class CamNet(nn.Module):
    """features -> GAP -> (dropout) -> linear, exposing the CAM."""

    def __init__(self, features: nn.Module, in_feats: int, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.features = features
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_feats, num_classes)

    def forward(self, x):
        a = self.features(x)
        return self.fc(self.dropout(a.mean(dim=(2, 3))))

    def forward_with_cam(self, x):
        """Returns logits and a CAM for the pneumonia class, normalised to [0, 1] per image."""
        a = self.features(x)                                   # B x K x h x w
        logits = self.fc(a.mean(dim=(2, 3)))
        cam = torch.einsum("k,bkhw->bhw", self.fc.weight[1] - self.fc.weight[0], a)
        cam = torch.relu(cam)
        cam = cam / (cam.flatten(1).amax(dim=1).view(-1, 1, 1) + 1e-6)
        return logits, cam


def build(name: str, pretrained: bool = True) -> CamNet:
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.conv1 = _first_conv_to_gray(m.conv1)
        feats = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        return CamNet(feats, 512)
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.features[0][0] = _first_conv_to_gray(m.features[0][0])
        return CamNet(m.features, 1280)
    if name == "small_cnn":  # trained from scratch: shows what transfer learning buys
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        feats = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256), block(256, 256))
        return CamNet(feats, 256)
    raise ValueError(f"unknown model {name}")


class ExportWrapper(nn.Module):
    """ONNX entry point: image -> (probabilities, CAM). Temperature scaling is baked in."""

    def __init__(self, net: CamNet, temperature: float = 1.0):
        super().__init__()
        self.net = net
        self.register_buffer("t", torch.tensor(float(temperature)))

    def forward(self, x):
        logits, cam = self.net.forward_with_cam(x)
        return torch.softmax(logits / self.t, dim=1), cam
