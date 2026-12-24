
"""Frozen VGG16 feature extraction for EEG images."""

import numpy as np
import torch
import torch.nn as nn

from torchvision.models import vgg16, VGG16_Weights


# Model configuration

IMAGE_SIZE = 224
FEATURE_DIM = 512
DEFAULT_BATCH_SIZE = 8

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

WEIGHTS = VGG16_Weights.IMAGENET1K_V1


# ImageNet normalization tensors

mean_tensor = torch.tensor(
    IMAGENET_MEAN,
    dtype=torch.float32
).view(1, 3, 1, 1)

std_tensor = torch.tensor(
    IMAGENET_STD,
    dtype=torch.float32
).view(1, 3, 1, 1)


# VGG16 feature extraction architecture

class VGG16FeatureExtractor(nn.Module):

    def __init__(self, pretrained_model):

        super().__init__()

        self.features = pretrained_model.features

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = torch.flatten(x, 1)

        return x


# Image preparation

def prepare_image_batch(images):

    images = np.asarray(images)

    assert images.ndim == 4

    assert images.shape[1:] == (
        IMAGE_SIZE,
        IMAGE_SIZE,
        3
    )

    assert images.dtype == np.uint8

    images = np.ascontiguousarray(images)

    tensor = torch.from_numpy(images)

    tensor = tensor.permute(
        0, 3, 1, 2
    ).contiguous()

    tensor = tensor.to(
        dtype=torch.float32
    ) / 255.0

    tensor = (
        tensor - mean_tensor
    ) / std_tensor

    assert torch.isfinite(tensor).all()

    return tensor


# Numerical precision configuration

def configure_precision():

    """Configure the validated GPU precision settings."""

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cudnn.allow_tf32 = False

    torch.backends.cudnn.benchmark = False


# Model loading

def load_vgg16_feature_extractor(device=None):

    """Load a frozen pretrained VGG16 extractor."""

    configure_precision()

    if device is None:

        device = torch.device(
            "cuda:0" if torch.cuda.is_available()
            else "cpu"
        )

    device = torch.device(device)

    pretrained_model = vgg16(weights=WEIGHTS)

    model = VGG16FeatureExtractor(
        pretrained_model
    )

    del pretrained_model

    for parameter in model.parameters():

        parameter.requires_grad = False

    model = model.to(device)

    model.eval()

    return model


# Feature extraction

def extract_vgg16_features(images, model):

    """Return a float32 matrix of 512-dimensional features."""

    device = next(model.parameters()).device

    assert not model.training

    batch_tensor = prepare_image_batch(images)

    batch_tensor = batch_tensor.to(device)

    with torch.inference_mode():

        features = model(batch_tensor)

    features = features.cpu().numpy().astype(
        np.float32,
        copy=False
    )

    assert features.shape == (
        len(images),
        FEATURE_DIM
    )

    assert np.isfinite(features).all()

    return features
