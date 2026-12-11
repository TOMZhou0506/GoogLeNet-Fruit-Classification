"""Compute per-channel RGB statistics on the training subset."""
import json
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder

DATA_DIR = Path(__file__).resolve().parent / "FruitsData2"
TRAIN_ROOT = DATA_DIR / "Training"
TEST_ROOT = DATA_DIR / "Test"
STATS_PATH = Path(__file__).with_name("mean_std.json")
CLASSES_PATH = Path(__file__).with_name("classes.json")
IMAGE_SIZE = (224, 224)


def split_indices(dataset):
    # Use the same split for normalization and training.
    train_size = len(dataset) * 8 // 10
    train, val = torch.utils.data.random_split(
        dataset, [train_size, len(dataset) - train_size],
        generator=torch.Generator().manual_seed(42),
    )
    return train.indices, val.indices


def load_stats(stats_path=STATS_PATH):
    """Load the training mean and standard deviation."""
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing {stats_path}. Run mean_std.py to compute training statistics.")
    return json.loads(stats_path.read_text(encoding="utf-8"))


def image_transform(stats, augment=False):
    """Apply random augmentation only to training images."""
    if augment:
        steps = [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(),
        ]
    else:
        steps = [transforms.Resize(IMAGE_SIZE)]
    steps.append(transforms.ToTensor())
    if stats is not None:
        steps.append(transforms.Normalize(stats["mean"], stats["std"]))
    return transforms.Compose(steps)


def calculate_stats():
    dataset = ImageFolder(TRAIN_ROOT, transform=transforms.Resize(IMAGE_SIZE))
    indices, _ = split_indices(dataset)
    total = np.zeros(3)
    pixels = 0
    # Count spatial pixels once per channel.
    for index in indices:
        image, _ = dataset[index]
        values = np.asarray(image, dtype=np.float64) / 255
        total += values.sum(axis=(0, 1))
        pixels += values.shape[0] * values.shape[1]
    mean = total / pixels

    # Accumulate squared deviations in a second pass.
    squared = np.zeros(3)
    for index in indices:
        image, _ = dataset[index]
        values = np.asarray(image, dtype=np.float64) / 255
        squared += np.square(values - mean).sum(axis=(0, 1))
    return {"mean": mean.tolist(), "std": np.sqrt(squared / pixels).tolist()}


if __name__ == "__main__":
    stats = calculate_stats()
    STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(stats)
