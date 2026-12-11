"""Classify one local image with the bundled GoogLeNet weights."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps

from mean_std import CLASSES_PATH, image_transform, load_stats
from model import GoogLeNet, Inception, get_device

WEIGHTS = Path(__file__).resolve().parent / "model" / "model.pth"


@torch.inference_mode()
def predict(image_path):
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    transform = image_transform(load_stats(), augment=False)
    with Image.open(image_path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        batch = transform(rgb).unsqueeze(0)

    device = get_device()
    model = GoogLeNet(Inception, num_classes=len(classes))
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.to(device).eval()
    logits = model(batch.to(device))
    scores, indices = logits.softmax(dim=1)[0].topk(min(3, len(classes)))
    return [(classes[i], score) for i, score in zip(indices.tolist(), scores.tolist())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Path to a local image")
    args = parser.parse_args()
    try:
        predictions = predict(args.image)
    except OSError as error:
        parser.error(str(error))
    for rank, (label, probability) in enumerate(predictions, start=1):
        print(f"{rank}. {label}: {probability:.2%}")
