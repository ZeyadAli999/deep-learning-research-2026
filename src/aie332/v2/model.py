"""CIFAR MobileNetV2-0.5 with the locked 32-by-32 stride schedule."""

import torch
from torch import nn

STAGES = ((1, 16, 1, 1), (6, 24, 2, 1), (6, 32, 3, 2), (6, 64, 4, 2),
          (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1))


def width(nominal: int) -> int:
    channels = nominal / 2
    rounded = max(8, int(channels + 4) // 8 * 8)
    return rounded + 8 if rounded < 0.9 * channels else rounded


def conv_bn(in_channels: int, out_channels: int, kernel: int, stride: int = 1,
            groups: int = 1, *, activate: bool = True) -> nn.Sequential:
    layers = [nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2,
                        groups=groups, bias=False),
              nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)]
    if activate:
        layers.append(nn.ReLU6())
    return nn.Sequential(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, expand: int, stride: int):
        super().__init__()
        hidden = in_channels * expand
        layers = [conv_bn(in_channels, hidden, 1)] if expand != 1 else []
        layers += [conv_bn(hidden, hidden, 3, stride, groups=hidden),
                   conv_bn(hidden, out_channels, 1, activate=False)]
        self.layers = nn.Sequential(*layers)
        self.residual = stride == 1 and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.layers(x)
        return x + result if self.residual else result


class CifarMobileNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        current = width(32)
        self.stem = conv_bn(3, current, 3)
        stages = []
        for expand, nominal, repeats, stride in STAGES:
            channels = width(nominal)
            layers = [InvertedResidual(current, channels, expand, stride)]
            layers.extend(InvertedResidual(channels, channels, expand, 1) for _ in range(repeats - 1))
            stages.append(nn.Sequential(*layers))
            current = channels
        self.stages = nn.Sequential(*stages)
        self.tail = conv_bn(current, 1280, 1)
        self.head = nn.Linear(1280, 10)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.tail(self.stages(self.stem(x))).mean(dim=(2, 3)))
