"""Image preprocessing used by the original robot observation checkpoints."""
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.ops import roi_align


class Frames(Dataset):
    def __init__(self, paths, root, size):
        self.paths = list(paths)
        self.root = root
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as image:
            image = image.convert("RGB")
            ratio = self.size / max(image.size)
            dimensions = tuple(round(length * ratio) for length in image.size)
            scaled = image.resize(dimensions, Image.Resampling.BILINEAR)
            left = (self.size - dimensions[0]) // 2
            top = (self.size - dimensions[1]) // 2
            canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
            canvas.paste(scaled, (left, top))
            whole = image.resize((224, 224), Image.Resampling.BILINEAR)
        bounds = torch.tensor([left, top, left + dimensions[0], top + dimensions[1]])
        return torch.from_numpy(np.array(canvas)).permute(2, 0, 1), (
            torch.from_numpy(np.array(whole)).permute(2, 0, 1)), bounds


def crop(x, box, size=224):
    indices = torch.arange(len(x), device=x.device, dtype=x.dtype)[:, None]
    return roi_align(x, torch.cat([indices, box.to(x.dtype)], dim=1), (size, size),
                     sampling_ratio=1, aligned=True)
