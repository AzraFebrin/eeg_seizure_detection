
"""Frozen InceptionV3 feature extraction for EEG images."""

import numpy as np
import torch
import torch.nn as nn

from torchvision.models import (
    inception_v3,
    Inception_V3_Weights
)


IMAGE_SIZE = 299
FEATURE_DIM = 2048

WEIGHTS = Inception_V3_Weights.IMAGENET1K_V1

IMAGENET_MEAN = list(WEIGHTS.transforms().mean)
IMAGENET_STD = list(WEIGHTS.transforms().std)


def configure_precision():

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cudnn.allow_tf32 = False

    torch.backends.cudnn.benchmark = False


def load_inceptionv3_feature_extractor(device=None):

    configure_precision()

    if device is None:

        device = torch.device(
            "cuda:0" if torch.cuda.is_available()
            else "cpu"
        )

    device = torch.device(device)

    model = inception_v3(
        weights=WEIGHTS,
        aux_logits=True,
        transform_input=True
    )

    model.AuxLogits = None
    model.aux_logits = False

    model.fc = nn.Identity()
    model.dropout = nn.Identity()

    for parameter in model.parameters():

        parameter.requires_grad = False

    model = model.to(device)

    model.eval()

    assert model.AuxLogits is None

    assert model.aux_logits is False

    assert model.transform_input is True

    assert not model.training

    assert all(
        not parameter.requires_grad
        for parameter in model.parameters()
    )

    return model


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

    mean_tensor = torch.tensor(
        IMAGENET_MEAN,
        dtype=torch.float32
    ).view(1, 3, 1, 1)

    std_tensor = torch.tensor(
        IMAGENET_STD,
        dtype=torch.float32
    ).view(1, 3, 1, 1)

    tensor = (
        tensor - mean_tensor
    ) / std_tensor

    assert torch.isfinite(tensor).all()

    return tensor


def extract_inceptionv3_features(images, model):

    assert not model.training

    assert model.AuxLogits is None

    assert not model.aux_logits

    assert model.transform_input is True

    assert not torch.backends.cuda.matmul.allow_tf32

    assert not torch.backends.cudnn.allow_tf32

    assert not torch.backends.cudnn.benchmark

    device = next(model.parameters()).device

    batch_tensor = prepare_image_batch(images)

    batch_tensor = batch_tensor.to(device)

    with torch.inference_mode():

        features = model(batch_tensor)

    assert isinstance(features, torch.Tensor)

    features = features.cpu().numpy().astype(
        np.float32,
        copy=False
    )

    assert features.shape == (
        len(images),
        FEATURE_DIM
    )

    assert np.isfinite(features).all()

    assert features.min() >= 0

    return features
