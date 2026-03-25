import torch
import torch.nn as nn
import torch.nn.functional as F


class StyleRM(nn.Module):
    """Style-based Recalibration Module."""

    def __init__(self, channels):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels * 2, channels // 8),
            nn.LeakyReLU(0.1),
            nn.Linear(channels // 8, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        avg_out = self.gap(x).view(b, c)
        max_out = self.gmp(x).view(b, c)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class FETResNet(nn.Module):
    """Feature-Enhanced TResNet (Simplified)."""

    def __init__(self, num_classes=80):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.style_rm = StyleRM(64)

        # Simple TResNet-style Block
        self.stage1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1),
            StyleRM(128),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = F.leaky_relu(self.bn1(self.conv1(x)), negative_slope=0.1)
        x = self.style_rm(x)
        x = self.stage1(x)
        return self.head(x)
