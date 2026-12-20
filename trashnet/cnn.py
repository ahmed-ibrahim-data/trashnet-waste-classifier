from torch import nn

from .config import CLASSES


def convolution(input_channels, output_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True),
    )


def build_cnn():
    return nn.Sequential(
        convolution(3, 24, stride=2),
        nn.MaxPool2d(2),
        convolution(24, 48),
        nn.MaxPool2d(2),
        convolution(48, 72),
        nn.MaxPool2d(2),
        convolution(72, 96),
        nn.AdaptiveAvgPool2d((2, 2)),
        nn.Flatten(),
        nn.Dropout(0.25),
        nn.Linear(96 * 4, len(CLASSES)),
    )
