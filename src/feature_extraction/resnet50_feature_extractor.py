
import numpy as np
import torch
import torch.nn as nn

from torchvision.models import (
    resnet50,
    ResNet50_Weights
)


IMAGE_SIZE = 224
FEATURE_DIM = 2048
DEFAULT_BATCH_SIZE = 8

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

WEIGHTS = ResNet50_Weights.IMAGENET1K_V1


mean_tensor = torch.tensor(
    IMAGENET_MEAN,
    dtype=torch.float32
).view(1, 3, 1, 1)


std_tensor = torch.tensor(
    IMAGENET_STD,
    dtype=torch.float32
).view(1, 3, 1, 1)


def configure_precision():

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cudnn.allow_tf32 = False

    torch.backends.cudnn.benchmark = False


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


def load_resnet50_feature_extractor(device=None):

    configure_precision()

    if device is None:

        device = (
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        )

    device = torch.device(device)

    model = resnet50(weights=WEIGHTS)

    assert model.fc.in_features == FEATURE_DIM

    model.fc = nn.Identity()

    for parameter in model.parameters():

        parameter.requires_grad = False

    model = model.to(device)

    model.eval()

    return model


def extract_resnet50_features(images, model):

    assert not model.training

    device = next(model.parameters()).device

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
