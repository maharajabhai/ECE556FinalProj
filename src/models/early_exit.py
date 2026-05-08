from typing import List

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ExitHead(nn.Module):
    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class EarlyExitCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, base_channels: int = 32) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                ConvBlock(in_channels, base_channels, stride=1),
                ConvBlock(base_channels, base_channels * 2, stride=2),
                ConvBlock(base_channels * 2, base_channels * 3, stride=2),
            ]
        )
        self.exits = nn.ModuleList(
            [
                ExitHead(base_channels, num_classes),
                ExitHead(base_channels * 2, num_classes),
                ExitHead(base_channels * 3, num_classes),
            ]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        logits = []
        for block, head in zip(self.blocks, self.exits):
            x = block(x)
            logits.append(head(x))
        return logits


def exit_loss(logits_per_exit: List[torch.Tensor], labels: torch.Tensor, weights=None) -> torch.Tensor:
    if weights is None:
        weights = [1.0 / len(logits_per_exit)] * len(logits_per_exit)
    losses = [w * nn.functional.cross_entropy(logits, labels) for w, logits in zip(weights, logits_per_exit)]
    return sum(losses)

