"""Neural networks for the damage / no-damage task.

Both models return ONE logit per image; sigmoid(logit) = P(damage).
"""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class SmallCNN(nn.Module):
    """Compact CNN trained from scratch.

    Four blocks of [3x3 conv -> batch norm -> ReLU -> 2x2 max pool]. The number of
    filters doubles in every block (f, 2f, 4f, 8f) while the image side halves
    (128 -> 64 -> 32 -> 16 -> 8). Global average pooling then gives 8f features,
    which go through dropout and one linear layer.
    """

    def __init__(self, filters=32, dropout=0.3, n_blocks=4):
        super().__init__()
        blocks, c_in = [], 3
        for b in range(n_blocks):
            c_out = filters * 2**b
            blocks += [
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(c_in, 1)

    def forward(self, x):
        x = self.features(x).mean(dim=(2, 3))  # global average pooling
        return self.head(self.dropout(x)).squeeze(1)


class ResNet18Binary(nn.Module):
    """ResNet18 with ImageNet weights and a new 1-logit head. All layers are trainable."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):
        return self.net(x).squeeze(1)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device():
    """Apple GPU if available, else NVIDIA GPU, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
