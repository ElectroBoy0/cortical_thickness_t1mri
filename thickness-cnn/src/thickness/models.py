"""Compact U-Net architecture for 2D and 2.5D cortical thickness regression."""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(Conv2d -> BatchNorm2d -> ReLU) * 2"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    """
    4-level U-Net:
    Encoder: 16, 32, 64, 128 channels
    Decoder: 64, 32, 16 channels
    Head: 1x1 Conv with bias initialized to training mean thickness.
    """
    def __init__(self, in_ch: int = 1, base: int = 16, bias_init: float = 2.5):
        super().__init__()
        self.in_ch = in_ch
        self.base = base

        # Encoder
        self.inc = DoubleConv(in_ch, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 2, base * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 4, base * 8))

        # Decoder
        self.up1 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(base * 4, base * 2)

        self.up3 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(base * 2, base)

        # Output head: 1x1 conv predicting continuous thickness in mm
        self.outc = nn.Conv2d(base, 1, kernel_size=1)

        # Initialize output bias to training set mean thickness
        if bias_init is not None:
            nn.init.constant_(self.outc.bias, bias_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        d1 = self.up1(x4)
        d1 = torch.cat([x3, d1], dim=1)
        d1 = self.conv1(d1)

        d2 = self.up2(d1)
        d2 = torch.cat([x2, d2], dim=1)
        d2 = self.conv2(d2)

        d3 = self.up3(d2)
        d3 = torch.cat([x1, d3], dim=1)
        d3 = self.conv3(d3)

        logits = self.outc(d3)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_unet(k: int = 0, base: int = 16, bias_init: float = 2.5) -> UNet:
    """Build UNet for a given context window k."""
    in_ch = 2 * k + 1
    return UNet(in_ch=in_ch, base=base, bias_init=bias_init)

