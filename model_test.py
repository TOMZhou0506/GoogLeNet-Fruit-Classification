import json
from pathlib import Path

import torch
import torch.utils.data as Data
from torchvision.datasets import ImageFolder

from mean_std import CLASSES_PATH, TEST_ROOT, image_transform, load_stats
from model import GoogLeNet, Inception, get_device


def test_val_data_process():
    stats = load_stats()
    test_transform = image_transform(stats, augment=False)
    test_data = ImageFolder(TEST_ROOT, transform=test_transform)
    if CLASSES_PATH.exists() and test_data.classes != json.loads(CLASSES_PATH.read_text(encoding="utf-8")):
        raise ValueError("Test folder labels do not match classes.json.")
    dataloader = Data.DataLoader(test_data, batch_size=32, shuffle=False, num_workers=0)
    return dataloader, test_data.classes


def print_confusion_summary(confusion, classes):
    """Report fruit accuracy, frequent errors and the confusion matrix."""
    n = len(classes)

    # Group labels by fruit to measure accuracy regardless of condition.
    if all("_" in name for name in classes):
        fruit_correct = {}
        fruit_total = {}
        for t in range(n):
            t_fruit = classes[t].split("_", 1)[0]
            fruit_total[t_fruit] = fruit_total.get(t_fruit, 0) + sum(confusion[t])
            for p in range(n):
                if classes[p].split("_", 1)[0] == t_fruit:
                    fruit_correct[t_fruit] = fruit_correct.get(t_fruit, 0) + confusion[t][p]

        total_samples = sum(fruit_total.values())
        total_fruit_ok = sum(fruit_correct.values())
        print(f"\nFruit accuracy (all conditions combined): {total_fruit_ok / total_samples:.4f} ({total_fruit_ok}/{total_samples})")
        for fruit in sorted(fruit_total):
            ok = fruit_correct.get(fruit, 0)
            tot = fruit_total[fruit]
            print(f"  - {fruit}: {ok / tot:.4f} ({ok}/{tot})")

    pairs = []
    for t in range(n):
        row_sum = sum(confusion[t])
        for p in range(n):
            if t != p and confusion[t][p] > 0:
                pairs.append((confusion[t][p], row_sum, classes[t], classes[p]))
    pairs.sort(reverse=True)
    if pairs:
        print("\nTop 15 errors (actual -> predicted):")
        for cnt, row_sum, t_name, p_name in pairs[:15]:
            print(f"  - {t_name} -> {p_name}: {cnt} images ({cnt / row_sum:.1%} of the true class)")

    print("\nConfusion matrix (rows: actual, columns: predicted):")
    for idx, name in enumerate(classes):
        print(f"  [{idx:2d}] {name}")
    header = "      " + "".join(f"{i:4d}" for i in range(n))
    print(header)
    for t in range(n):
        row = "".join(f"{confusion[t][p]:4d}" for p in range(n))
        print(f"  [{t:2d}] {row}")


def test_model_process(model, test_dataloader, classes):
    device = get_device()
    print(f"Evaluation device: {device}")

    model = model.to(device)
    model.eval()

    n = len(classes)
    test_corrects = 0
    test_num = 0
    class_correct = [0] * n
    class_total = [0] * n
    confusion = [[0] * n for _ in range(n)]

    with torch.no_grad():
        for test_data_x, test_data_y in test_dataloader:
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)

            output = model(test_data_x)
            pre_lab = torch.argmax(output, dim=1)

            test_corrects += torch.sum(pre_lab == test_data_y).item()
            test_num += test_data_x.size(0)

            for pred, target in zip(pre_lab.tolist(), test_data_y.tolist()):
                class_total[target] += 1
                confusion[target][pred] += 1
                if pred == target:
                    class_correct[target] += 1

    test_acc = test_corrects / test_num
    print(f"Test accuracy: {test_acc:.4f} ({test_corrects}/{test_num})")
    for idx, cls_name in enumerate(classes):
        if class_total[idx] > 0:
            cls_acc = class_correct[idx] / class_total[idx]
            print(f"  - {cls_name}: {cls_acc:.4f} ({class_correct[idx]}/{class_total[idx]})")

    print_confusion_summary(confusion, classes)


if __name__ == "__main__":
    test_dataloader, classes = test_val_data_process()
    model_path = Path(__file__).resolve().parent / "model" / "model.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing weights at {model_path}. Run model_train.py first.")

    model = GoogLeNet(Inception, num_classes=len(classes))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    test_model_process(model, test_dataloader, classes)
