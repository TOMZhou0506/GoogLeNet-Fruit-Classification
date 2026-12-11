import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
import torch.utils.data as Data
from torchvision.datasets import ImageFolder

from mean_std import CLASSES_PATH, TRAIN_ROOT, image_transform, load_stats, split_indices
from model import GoogLeNet, Inception, get_device

MODEL_DIR = Path(__file__).resolve().parent / "model"


def save_classes(classes):
    """Store labels in the same order as the classifier outputs."""
    temp = CLASSES_PATH.with_suffix(".json.tmp")
    temp.write_text(json.dumps(classes, indent=2) + "\n", encoding="utf-8")
    temp.replace(CLASSES_PATH)


def save_atomic(data, path):
    temp_path = path.with_suffix(".tmp")
    torch.save(data, temp_path)
    temp_path.replace(path)


def train_val_data_process(checkpoint=None, augment=True):
    stats = load_stats()
    train_transform = image_transform(stats, augment=augment)
    val_transform = image_transform(stats, augment=False)

    train_dataset = ImageFolder(TRAIN_ROOT, transform=train_transform)
    val_dataset = ImageFolder(TRAIN_ROOT, transform=val_transform)

    if checkpoint is None:
        train_indices, val_indices = split_indices(train_dataset)
    else:
        if checkpoint.get("classes", train_dataset.classes) != train_dataset.classes:
            raise ValueError("Training labels differ from the checkpoint.")
        expected_len = checkpoint.get("dataset_len")
        if expected_len is not None and expected_len != len(train_dataset):
            raise ValueError(
                f"Dataset size changed from {expected_len} to {len(train_dataset)}. Archive the checkpoint before restarting."
            )
        train_indices = checkpoint["train_indices"]
        val_indices = checkpoint["val_indices"]

    train_data = Data.Subset(train_dataset, train_indices)
    val_data = Data.Subset(val_dataset, val_indices)

    train_dataloader = Data.DataLoader(
        dataset=train_data,
        batch_size=32,
        shuffle=True,
        num_workers=4,
    )

    val_dataloader = Data.DataLoader(
        dataset=val_data,
        batch_size=32,
        shuffle=False,
        num_workers=4,
    )

    return train_dataloader, val_dataloader, train_dataset.classes


def train_model_process(model, train_dataloader, val_dataloader, num_epochs, checkpoint=None):
    device = get_device()
    print(f"Training device: {device}")
    # Move parameters before constructing the optimizer.
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_path = MODEL_DIR / "model.pth"
    classes = train_dataloader.dataset.dataset.classes
    start_epoch = 0
    best_acc = -1.0
    history = {name: [] for name in ("train_loss_all", "val_loss_all", "train_acc_all", "val_acc_all")}
    elapsed = 0.0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_acc = checkpoint["best_acc"]
        history = checkpoint["history"]
        elapsed = checkpoint["elapsed"]
        torch.set_rng_state(checkpoint["rng"])
        if checkpoint["epoch_is_best"]:
            save_atomic(checkpoint["model"], best_path)
        save_classes(classes)
        print(f"Restored {start_epoch} of {num_epochs} epochs.")

    train_loss_all = history["train_loss_all"]
    val_loss_all = history["val_loss_all"]
    train_acc_all = history["train_acc_all"]
    val_acc_all = history["val_acc_all"]
    since = time.monotonic()
    for epoch in range(start_epoch, num_epochs):
        print("Epoch {}/{}".format(epoch + 1, num_epochs))
        print("-" * 10)

        train_loss = 0.0
        train_corrects = 0
        val_loss = 0.0
        val_corrects = 0
        train_num = 0
        val_num = 0

        model.train()
        for b_x, b_y in train_dataloader:
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            output = model(b_x)

            pre_lab = torch.argmax(output, dim=1)
            loss = criterion(output, b_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # Weight each batch by its size, including a partial final batch.
            train_loss += loss.item() * b_x.size(0)
            train_corrects += torch.sum(pre_lab == b_y)
            train_num += b_x.size(0)

        model.eval()
        with torch.no_grad():
            for b_x, b_y in val_dataloader:
                b_x = b_x.to(device)
                b_y = b_y.to(device)
                output = model(b_x)
                pre_lab = torch.argmax(output, dim=1)

                loss = criterion(output, b_y)
                val_loss += loss.item() * b_x.size(0)
                val_corrects += torch.sum(pre_lab == b_y)
                val_num += b_x.size(0)

        train_loss_all.append(train_loss / train_num)
        train_acc_all.append(train_corrects.item() / train_num)
        val_loss_all.append(val_loss / val_num)
        val_acc_all.append(val_corrects.item() / val_num)

        current_lr = optimizer.param_groups[0]["lr"]
        print("Learning rate: {:.6f} | Training loss: {:.4f} | Accuracy: {:.2%}".format(
            current_lr, train_loss_all[-1], train_acc_all[-1]
        ))
        print("Validation loss: {:.4f} | Accuracy: {:.2%}".format(val_loss_all[-1], val_acc_all[-1]))
        scheduler.step()

        epoch_is_best = val_acc_all[-1] > best_acc
        best_acc = max(best_acc, val_acc_all[-1])
        time_use = elapsed + time.monotonic() - since
        # Save progress first so a restart can recover interrupted best-weight writes.
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_acc": best_acc,
            "epoch_is_best": epoch_is_best,
            "history": history,
            "train_indices": train_dataloader.dataset.indices,
            "val_indices": val_dataloader.dataset.indices,
            "dataset_len": len(train_dataloader.dataset.dataset),
            "classes": classes,
            "rng": torch.get_rng_state(),
            "elapsed": time_use,
        }
        save_atomic(state, MODEL_DIR / "last_checkpoint.pth")
        if epoch_is_best:
            save_atomic(state["model"], best_path)
            save_classes(classes)
        print("Checkpoint saved. Elapsed time: {:.0f}m {:.0f}s".format(time_use // 60, time_use % 60))

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
    train_process = pd.DataFrame({"epoch": range(len(train_loss_all)), **history})
    return train_process


def plot_history(history, title):
    """Plot one-based epochs for both live and archived runs."""
    from matplotlib.ticker import PercentFormatter

    epochs = range(1, len(history["train_loss_all"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    for ax, metric, label in zip(axes, ("loss", "acc"), ("Cross-entropy loss", "Accuracy")):
        metric_name = "accuracy" if metric == "acc" else "loss"
        for split, name, color, marker in (
            ("train", "Training", "#17629b", "o"),
            ("val", "Validation", "#bb4a15", "s"),
        ):
            ax.plot(epochs, history[f"{split}_{metric}_all"], label=f"{name} {metric_name}",
                    color=color, marker=marker, markersize=4, linewidth=2)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.set_xticks([1, *range(5, len(epochs) + 1, 5)])
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper right" if metric == "loss" else "lower right")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig


def matplot_acc_loss(train_process):
    plot_history(train_process, "GoogLeNet | Training and validation")
    plt.show()


if __name__ == '__main__':
    checkpoint_path = MODEL_DIR / "last_checkpoint.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu") if checkpoint_path.exists() else None
    train_dataloader, val_dataloader, classes = train_val_data_process(checkpoint, augment=True)
    net = GoogLeNet(Inception, num_classes=len(classes))
    print(f"Found {len(classes)} classes: {classes}")
    train_process = train_model_process(net, train_dataloader, val_dataloader, num_epochs=30, checkpoint=checkpoint)
    matplot_acc_loss(train_process)
