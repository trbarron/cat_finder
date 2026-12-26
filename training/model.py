"""IMX500-friendly MobileNetV2 classifier and low-light-aware augmentations."""
import random

import torch
import torch.nn as nn
from torchvision import models, transforms

from dataset_utils import CLASSES, IMG_SIZE


class RandomGammaAndNoise:
    """Apply mild gamma shifts and sensor noise to simulate dusk/long-exposure lighting."""

    def __init__(self, gamma_range=(0.65, 1.55), noise_std=0.025, p=0.5):
        self.gamma_range = gamma_range
        self.noise_std = noise_std
        self.p = p

    def __call__(self, tensor):
        if random.random() > self.p:
            return tensor
        gamma = random.uniform(*self.gamma_range)
        out = tensor.clamp(1e-4, 1.0).pow(gamma)
        if self.noise_std > 0:
            out = (out + torch.randn_like(out) * random.uniform(0.0, self.noise_std)).clamp(0.0, 1.0)
        return out


def build_transforms(train=True, img_size=IMG_SIZE):
    """Build IMX500-matching [-1, 1] transforms (with low-light augmentation for train)."""
    norm = transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    if not train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=6, translate=(0.04, 0.04), scale=(0.94, 1.06)),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.04),
        transforms.ToTensor(),
        RandomGammaAndNoise(),
        norm,
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0),
    ])


class CatClassifier(nn.Module):
    """MobileNetV2 (256x256 RGB) using static AvgPool2d(8) for clean IMX500/ONNX export."""

    def __init__(self, num_classes=len(CLASSES), pretrained=True, dropout=0.2):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.pool = nn.AvgPool2d(kernel_size=IMG_SIZE // 32)
        self.flatten = nn.Flatten(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(backbone.last_channel, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        return self.fc(x)


class SoftmaxClassifier(nn.Module):
    """Wraps CatClassifier with Softmax so IMX500 outputs probabilities matching cat_finder.py."""

    def __init__(self, base_model):
        super().__init__()
        self.base = base_model
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        return self.softmax(self.base(x))
