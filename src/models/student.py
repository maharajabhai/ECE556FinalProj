import torch
from torch import nn

from .early_exit import ConvBlock


class StudentKWS(nn.Module):
    def __init__(self, num_classes: int = 10, channels: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(1, channels, stride=1),
            ConvBlock(channels, channels * 2, stride=2),
            ConvBlock(channels * 2, channels * 2, stride=2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())

