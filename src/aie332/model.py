"""CIFAR ResNet-20 with parameter-free option-A shortcuts."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        if stride not in (1, 2) or (stride == 1 and in_channels != out_channels):
            raise ValueError("Invalid CIFAR residual transition")
        self.stride = stride
        self.channel_padding = out_channels - in_channels
        if self.channel_padding < 0 or self.channel_padding % 2:
            raise ValueError("Option A requires an even, nonnegative channel increase")
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def shortcut(self, x):
        if self.stride == 1:
            return x
        pad = self.channel_padding // 2
        return F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, pad, pad))

    def forward(self, x):
        residual = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(residual + self.shortcut(x))


class CifarResNet20(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
        )
        self.stages = nn.Sequential(
            self._stage(16, 16, 1),
            self._stage(16, 32, 2),
            self._stage(32, 64, 2),
        )
        self.head = nn.Linear(64, 10)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            if isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _stage(in_channels, channels, stride):
        return nn.Sequential(
            ResidualBlock(in_channels, channels, stride),
            ResidualBlock(channels, channels),
            ResidualBlock(channels, channels),
        )

    def forward(self, x):
        x = self.stages(self.stem(x))
        return self.head(torch.mean(x, dim=(2, 3)))
