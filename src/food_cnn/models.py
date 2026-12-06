"""The three models of each task, written in PyTorch.

Every model takes a batch of RGB images with pixel values in [0, 1], shape (N, 3, H, W),
and returns logits: one per image for the binary task, one per class for the multiclass
task. The sigmoid / softmax of the output layer is applied inside the loss function
(`BCEWithLogitsLoss`, `CrossEntropyLoss`), which is the same maths and numerically safer.

    Model 1  "simple"  two conv + max-pool blocks and a dense layer, trained from scratch
    Model 2  "deeper"  a deeper or regularised CNN, trained from scratch
                       binary:     three blocks of two 'same' convolutions, dropout
                       multiclass: two blocks with batch normalisation, dropout
    Model 3  "vgg16"   VGG16 pre-trained on ImageNet, frozen, with a new dense head

The layer sizes follow the Keras model summaries printed in the thesis, so the number of
trainable parameters is the same (see `thesis.TRAINABLE_PARAMETERS` and the tests). The
dropout rates and learning rates are the ones used in the thesis experiments. Weights are
initialised as Keras does by default (Glorot uniform, zero bias), and batch normalisation
uses the Keras defaults (momentum 0.99, epsilon 0.001).
"""

from __future__ import annotations

import torch
from torch import nn

# Dropout rates used in the thesis experiments.
DROPOUT_DEEPER_BINARY = 0.5       # Model 2, binary task
DROPOUT_DEEPER_MULTICLASS = 0.2   # Model 2, multiclass task
DROPOUT_VGG16_HEAD = 0.5          # Model 3, both tasks

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _glorot_init(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def _conv_out(size: int, kernel: int = 3, padding: int = 0, stride: int = 1) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def simple_cnn(image_size: int, num_outputs: int) -> nn.Sequential:
    """Model 1: conv(32) -> pool -> conv(64) -> pool -> dense(128) -> output."""
    s = _conv_out(image_size) // 2          # 3x3 'valid' convolution, then 2x2 max-pool
    s = _conv_out(s) // 2
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * s * s, 128), nn.ReLU(),
        nn.Linear(128, num_outputs),
    )
    _glorot_init(model)
    return model


def deeper_cnn(image_size: int, num_outputs: int,
               dropout: float = DROPOUT_DEEPER_BINARY) -> nn.Sequential:
    """Model 2 of the binary task: three blocks of two 3x3 'same' convolutions (32, 64, 128
    filters), each block followed by 2x2 max-pooling, then dense(256) and dropout."""
    layers: list[nn.Module] = []
    in_ch = 3
    for out_ch in (32, 64, 128):
        layers += [
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        ]
        in_ch = out_ch
    s = image_size // 8
    layers += [
        nn.Flatten(),
        nn.Linear(128 * s * s, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, num_outputs),
    ]
    model = nn.Sequential(*layers)
    _glorot_init(model)
    return model


def _bn(channels: int, dims: int) -> nn.Module:
    cls = nn.BatchNorm2d if dims == 2 else nn.BatchNorm1d
    return cls(channels, eps=1e-3, momentum=0.01)


def deeper_cnn_bn(image_size: int, num_outputs: int,
                  dropout: float = DROPOUT_DEEPER_MULTICLASS) -> nn.Sequential:
    """Model 2 of the multiclass task: two blocks of 'same' convolution + batch norm +
    max-pooling (32, 64 filters), then dense(128) + batch norm + dropout."""
    s = image_size // 4
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), _bn(32, 2), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), _bn(64, 2), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * s * s, 128), nn.ReLU(), _bn(128, 1), nn.Dropout(dropout),
        nn.Linear(128, num_outputs),
    )
    _glorot_init(model)
    return model


class Normalize(nn.Module):
    """Standardise each colour channel with the ImageNet mean and standard deviation,
    the input statistics the pre-trained VGG16 weights expect."""

    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class Scale(nn.Module):
    """Multiply the input by a constant. `Scale(255)` in front of a model makes it see pixel
    values from 0 to 255 instead of 0 to 1 (used to study the effect of input scaling)."""

    def __init__(self, factor: float):
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.factor


class TransferModel(nn.Module):
    """A frozen convolutional base followed by a trainable head.

    `backbone` maps images to feature maps and is never updated; `head` is trained.
    Because the base is frozen and deterministic, its output can be computed once per
    image and reused in every epoch (see `train.extract_features`).
    """

    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head
        for p in self.backbone.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()     # the frozen base always runs in inference mode
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def vgg16_transfer(image_size: int, num_outputs: int, pretrained: bool = True,
                   dropout: float | None = DROPOUT_VGG16_HEAD) -> TransferModel:
    """Model 3: VGG16 convolutional base (ImageNet weights, frozen) + flatten + dense(256)
    + dropout + output layer."""
    from torchvision.models import VGG16_Weights, vgg16

    weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    base = vgg16(weights=weights).features      # 13 conv layers, 5 max-pools: size / 32
    s = image_size // 32
    head_layers: list[nn.Module] = [nn.Flatten(), nn.Linear(512 * s * s, 256), nn.ReLU()]
    if dropout:
        head_layers.append(nn.Dropout(dropout))
    head_layers.append(nn.Linear(256, num_outputs))
    head = nn.Sequential(*head_layers)
    _glorot_init(head)
    return TransferModel(nn.Sequential(Normalize(), base), head)


MODEL_NAMES = ("simple", "deeper", "vgg16")
DESCRIPTIONS = {
    "simple": "Model 1: simple CNN",
    "deeper": "Model 2: deeper CNN",
    "vgg16": "Model 3: VGG16 transfer",
}
# Learning rate of Adam: Keras' default 1e-3 for Model 1, 1e-4 for Model 2 and the VGG16 head.
LEARNING_RATES = {"simple": 1e-3, "deeper": 1e-4, "vgg16": 1e-4}


def build_model(name: str, task, pretrained: bool = True) -> nn.Module:
    """Build model `name` ("simple", "deeper" or "vgg16") for a `config.Task`."""
    outputs = 1 if task.is_binary else task.num_classes
    if name == "simple":
        return simple_cnn(task.image_size, outputs)
    if name == "deeper":
        builder = deeper_cnn if task.is_binary else deeper_cnn_bn
        return builder(task.image_size, outputs)
    if name == "vgg16":
        return vgg16_transfer(task.image_size, outputs, pretrained=pretrained)
    raise ValueError(f"unknown model {name!r}, expected one of {MODEL_NAMES}")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
