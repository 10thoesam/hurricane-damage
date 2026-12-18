"""neural nets for damage vs no damage

both models spit out ONE logit per image -> sigmoid(logit) = P(damage)
"""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class SmallCNN(nn.Module):
    """small cnn trained from scratch

    4 blocks of [3x3 conv -> batch norm -> relu -> 2x2 max pool] / filters double
    every block (f, 2f, 4f, 8f) while the image side halves
    (128 -> 64 -> 32 -> 16 -> 8) / then global avg pooling gives 8f features
    which go thru dropout and one linear layer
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
        # global avg pooling
        x = self.features(x).mean(dim=(2, 3))
        return self.head(self.dropout(x)).squeeze(1)


class ResNet18Binary(nn.Module):
    """resnet18 w/ imagenet weights and a new 1 logit head / every layer is trainable"""

    def __init__(self, pretrained=True):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):
        return self.net(x).squeeze(1)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device():
    """apple gpu if we have it, else nvidia gpu, else cpu"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
