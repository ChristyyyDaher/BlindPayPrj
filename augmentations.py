# Tensor-only augmentation effects
from abc import ABC, abstractmethod
import torch
import torch.nn.functional as F


class Augmentation(ABC):
    """Abstract interface for an image transformation."""

    @abstractmethod
    def apply(self, image):
        """Return a transformed tensor without altering the input."""


class FoldAugmentation(Augmentation):
    """Approximate a fold by masking a narrow edge; not a physical fold model."""

    def apply(self, image):
        x = image.clone()
        width = x.shape[-1]
        n = max(1, int(width * float(torch.empty(()).uniform_(0.08, 0.23))))
        if torch.rand(()) < 0.5:
            x[:, :, :n] = x[:, :, n:n+1].flip(-1) * 0.55
        else:
            x[:, :, -n:] = x[:, :, -n-1:-n] * 0.55
        return x.clamp(0, 1)


class BlurAugmentation(Augmentation):
    """Simulate blur with a local tensor average."""

    def apply(self, image):
        k = 3 if torch.rand(()) < 0.5 else 5
        padded = F.pad(image.unsqueeze(0), (k//2,)*4, mode="reflect")
        return F.avg_pool2d(padded, kernel_size=k, stride=1).squeeze(0)


class LightingAugmentation(Augmentation):
    """Adjust brightness and contrast with broadcasting."""

    def apply(self, image):
        brightness = torch.empty(()).uniform_(0.55, 1.35)
        contrast = torch.empty(()).uniform_(0.75, 1.25)
        mean = image.mean(dim=(1, 2), keepdim=True)
        return ((image - mean) * contrast + mean).mul(brightness).clamp(0, 1)


class NoiseAugmentation(Augmentation):
    """Add Gaussian noise to image pixels."""

    def apply(self, image):
        return (image + 0.025 * torch.randn_like(image)).clamp(0, 1)


class OrientationAugmentation(Augmentation):
    """Occasionally rotate or flip the tensor."""

    def apply(self, image):
        x = torch.rot90(image, int(torch.randint(0, 4, ()).item()), (1, 2))
        return x.flip(2) if torch.rand(()) < 0.5 else x


class CropAugmentation(Augmentation):
    """Crop a small border using slicing, then resize to the original shape."""

    def apply(self, image):
        h, w = image.shape[-2:]
        top = int(torch.randint(0, max(1, h // 10 + 1), ()).item())
        left = int(torch.randint(0, max(1, w // 10 + 1), ()).item())
        bottom = h - int(torch.randint(0, max(1, h // 10 + 1), ()).item())
        right = w - int(torch.randint(0, max(1, w // 10 + 1), ()).item())
        cropped = image[:, top:bottom, left:right]
        return F.interpolate(cropped.unsqueeze(0), size=(h,w),
                             mode="bilinear", align_corners=False).squeeze(0)


class RandomAugmentations(Augmentation):
    """Compose interchangeable augmentations without checking their types."""

    def __init__(self, effects, probability=0.4):
        self.__effects = list(effects)
        self.__probability = probability

    def apply(self, image):
        x = image
        for effect in self.__effects:
            if torch.rand(()) < self.__probability:
                x = effect.apply(x)
        return x


def make_augmentations(probability):
    """Build the custom training-only pipeline."""
    return RandomAugmentations([FoldAugmentation(), BlurAugmentation(),
                                LightingAugmentation(), NoiseAugmentation(),
                                OrientationAugmentation(), CropAugmentation()], probability)
