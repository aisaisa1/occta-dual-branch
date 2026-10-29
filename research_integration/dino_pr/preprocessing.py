"""224px native crop geometry, with an explicit checkpoint-specific normalization."""
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _rgb(image):
    return image.convert("RGB")


def build_preprocess(normalize=True):
    # Do not use DINOv2's timm default (518), resize to 256, or stochastic crops.
    steps = [transforms.Lambda(_rgb), transforms.CenterCrop(224), transforms.ToTensor()]
    if normalize:
        steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(steps)
