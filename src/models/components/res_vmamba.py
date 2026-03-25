import torch
import torch.nn as nn
import torch.nn.functional as F


class MambaBlockLite(nn.Module):
    """A pure-PyTorch lightweight linear-attention proxy for Selective Scan."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim * 2)
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        L = H * W
        shortcut = x
        # Project to sequence
        x = x.permute(0, 2, 3, 1).reshape(B, L, C)
        x = self.norm(x)

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.transpose(1, 2)
        x = self.conv(x)
        x = F.silu(x)
        # Gating like Mamba
        x = x * torch.sigmoid(z.transpose(1, 2))

        x = x.transpose(1, 2)
        x = self.out_proj(x)
        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return shortcut + x


class ResVMamba(nn.Module):
    """Residual VMamba (Simplified for prototyping)."""

    def __init__(self, num_classes=80):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.blocks = nn.Sequential(
            MambaBlockLite(64), MambaBlockLite(64), MambaBlockLite(64)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)
