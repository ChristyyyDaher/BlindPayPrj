# BanknoteDataset with tensor conversion
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps
from data_prep import LabelMap


def load_tensor(path_or_image, image_size=224):
    """Convert RGB HWC uint8 to resized CHW float32 in [0,1]."""
    if isinstance(path_or_image, Image.Image):
        image = ImageOps.exif_transpose(path_or_image).convert("RGB")
    else:
        with Image.open(path_or_image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    raw = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True))
    return raw.permute(2, 0, 1).float() / 255.0


@lru_cache(maxsize=2048)
def cached_tensor(path, image_size, modified_ns, file_size):
    """Cache resized originals in RAM; file metadata invalidates changed photos."""
    return load_tensor(path, image_size)


class BanknoteDataset(Dataset):
    """A dataset selecting one frozen split and optional real condition."""

    def __init__(self, root, rows, split, condition=None, transform=None, image_size=224,
                 cache_images=False):
        self.__root = Path(root)
        self.__rows = [dict(r) for r in rows if r["split"] == split
                       and (condition is None or r["condition"] == condition)]
        self.__labels = LabelMap()
        self.__transform = transform
        self.__size = image_size
        self.__cache_images = cache_images
        if not self.__rows:
            raise ValueError(f"No samples for {split}/{condition}.")

    def __len__(self):
        """Number of photographs."""
        return len(self.__rows)

    def __getitem__(self, idx):
        """Return one CHW float tensor and its int64 label."""
        row = self.__rows[idx]
        path = self.__root / row["path"]
        if self.__cache_images:
            stat = path.stat()
            x = cached_tensor(str(path.resolve()), self.__size, stat.st_mtime_ns, stat.st_size)
        else:
            x = load_tensor(path, self.__size)
        if self.__transform is not None:
            x = self.__transform.apply(x.clone())
        y = torch.tensor(self.__labels.index(row["label"]), dtype=torch.long)
        return x, y

    def metadata(self, idx):
        """Return a copy of an image's metadata."""
        return dict(self.__rows[idx])
