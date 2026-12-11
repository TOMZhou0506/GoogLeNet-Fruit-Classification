[English](README.md) | [中文](README_zh.md)

# GoogLeNet · Fruit quality classification

A PyTorch implementation of GoogLeNet built from scratch. On the same 2,035 FruitVision images, **15-class accuracy rose from 84.96% to 97.69%**. Of the 259 fewer errors, 233 came from distinguishing conditions within the same fruit species.

> These are results on the original split. A later file audit found 38 test images duplicated across splits. The model predicts visual dataset labels, including `Formalin-mixed`. It cannot establish chemical content or food safety.

## Run a prediction

With Python 3.11 or 3.12, run these commands in a terminal. The repository includes the weights, RGB statistics and ordered labels. Supply your own image.

```bash
git clone https://github.com/TOMZhou0506/GoogLeNet-Fruit-Classification.git
cd GoogLeNet-Fruit-Classification
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision pillow numpy
python predict.py --image "/path/to/your/apple.jpg"
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. For NVIDIA GPUs, use the matching torch and torchvision command from the [PyTorch installer](https://pytorch.org/get-started/locally/). Device priority is CUDA → Apple MPS → CPU.

[predict.py](predict.py) corrects EXIF orientation, converts to RGB, resizes to 224 × 224 and applies training statistics. It ranks the 15 softmax scores and prints the top three. Example from one test image:

```text
1. Apple_Fresh: 98.62%
2. Apple_Formalin-mixed: 1.35%
3. Apple_Rotten: 0.02%
```

## Experiment overview

| Run | Classes | Epochs | Final train accuracy | Best validation accuracy (epoch) | Test accuracy |
|---|---:|---:|---:|---:|---:|
| Fruits-360 | 5 | 20 | 100% | 100% (2) | — |
| FruitVision · Baseline | 15 | 20 | 83.39% | 86.08% (20) | 84.96% |
| FruitVision · Optimized | 15 | 30 | 99.40% | 97.91% (28) | 97.69% |

Epochs start at 1. The first experiment has no reported test score. Only the two FruitVision runs share the same classes, training and validation indices, and test set.

### 1 · Problem — an easy validation set

I moved from a cat–dog exercise to multi-class fruit recognition to study which visual differences the network could learn. I implemented the [GoogLeNet design](https://arxiv.org/abs/1409.4842) in [model.py](model.py) with nine Inception modules. Each concatenates four branches along the channel axis:

```text
RGB → stem → Inception × 2 → pool → Inception × 5 → pool → Inception × 2
    → global average pooling → flatten → dropout → linear (1024 → 15)

Inception:  1×1  |  1×1 → 3×3  |  1×1 → 5×5  |  3×3 max pool → 1×1
```

The 1×1 projections reduce channel counts before expensive spatial convolutions. Global average pooling reduces each final feature map to one value. The diagram shows the optimized classifier.

![Fruits-360 training and validation curves](assets/fruits360.png)

On [Fruits-360](https://github.com/fruits-360/fruits-360-100x100), the random split contained 1,954 training and 489 validation images. In epoch 2 validation accuracy reached 100%. In epoch 3 training accuracy also reached 100%. Both losses later rounded to 0.0000.

Adjacent frames of a rotating fruit can cross an image-level split. A uniform white background also makes silhouettes easy to isolate. Both could inflate validation scores. Testing on unseen specimens and varied backgrounds would distinguish these hypotheses from genuine generalization.

### 2 · Diagnosis — which labels were confused?

FruitVision contains phone photographs taken under natural and indoor lighting. Five fruits (apple, banana, grape, mango and orange) each have three condition labels: Fresh, Rotten and Formalin-mixed. The baseline learned fruit identity more reliably than condition.

![FruitVision baseline learning curves](assets/fruitvision_baseline.png)

Over 20 epochs, training loss fell from 2.9534 to 0.4041 and validation loss from 1.0420 to 0.3719. Validation accuracy peaked in the final epoch. The confusion matrix identified a more specific target: **275 of 306 errors (89.9%)** preserved the fruit but missed its condition.

On Apple Silicon M2, I enabled GPU training through MPS. To avoid unsupported float64 operations on MPS, the loop transfers scalar counts with `.item()` and computes accuracy in Python.

### 3 · Optimization — three changes tested together

1. **Architecture.** Wrap bias-free convolutions, BatchNorm2d and ReLU in `BasicConv2d`. Add `Dropout(0.4)` before the classifier to regularize the pooled features.
2. **Schedule.** Train for 30 epochs with Adam and `CosineAnnealingLR`, reducing the learning rate from 0.001 to 0.00001 over the cycle.
3. **Augmentation.** Remove `ColorJitter` because changing brightness and color might obscure surface gloss or discoloration. Keep random resized crops and horizontal flips.

![Optimized FruitVision learning curves](assets/fruitvision_optimized.png)

At epoch 20 the optimized run already reached 94.33% validation accuracy, 8.25 percentage points above the baseline. It peaked at 97.91% in epoch 28 and ended at 97.60% in epoch 30. Final training and validation losses were 0.0210 and 0.0748. Isolating each change’s contribution would require ablations.

### 4 · Verification — test errors by type

| Metric | Baseline | Optimized |
|---|---:|---:|
| Exact 15-class accuracy | 84.96% (1,729/2,035) | **97.69% (1,988/2,035)** |
| Fruit accuracy, ignoring condition | 98.48% (2,004/2,035) | 99.75% (2,030/2,035) |
| Wrong fruit | 31 | 5 |
| Correct fruit, wrong condition | 275 | 42 |
| Total errors | 306 | 47 |

**Confusion matrix excerpt.** Each row covers the same 153 actual `Apple_Fresh` images. Columns count predictions. The last column combines all non-apple predictions.

| Run | Apple_Fresh | Apple_Rotten | Apple_Formalin-mixed | Other fruit |
|---|---:|---:|---:|---:|
| Baseline | 84 | 34 | 31 | 4 |
| Optimized | 141 | 0 | 12 | 0 |

Recall rose from **54.90% to 92.16%**. All 12 remaining errors for fresh apples were predictions of Apple_Formalin-mixed. In the reverse direction, 6 treated apples were classified as fresh. Together these account for 18 of 47 errors (38.3%).

<details>
<summary>Full optimized confusion matrix · CPU evaluation · rows: actual, columns: predicted</summary>

```text
         0   1   2   3   4   5   6   7   8   9  10  11  12  13  14
  [ 0] 121   6   2   0   0   0   0   0   0   0   0   0   0   0   0  Apple_Formalin-mixed
  [ 1]  12 141   0   0   0   0   0   0   0   0   0   0   0   0   0  Apple_Fresh
  [ 2]   3   2 120   1   0   0   0   0   0   0   0   0   0   0   0  Apple_Rotten
  [ 3]   0   0   0 132   0   0   0   0   0   0   0   0   0   0   0  Banana_Formalin-mixed
  [ 4]   0   0   0   1 149   0   0   0   0   0   0   0   0   0   0  Banana_Fresh
  [ 5]   0   0   0   0   0 127   0   0   0   0   0   0   0   0   0  Banana_Rotten
  [ 6]   0   0   0   0   0   0 120   2   0   0   0   0   0   0   0  Grape_Formalin-mixed
  [ 7]   0   0   0   0   0   0   0 150   4   0   0   0   0   0   0  Grape_Fresh
  [ 8]   0   0   0   0   0   0   1   3 122   0   0   0   0   0   0  Grape_Rotten
  [ 9]   0   0   0   0   0   0   0   0   1 123   0   0   0   0   0  Mango_Formalin-mixed
  [10]   0   0   0   0   1   0   0   0   0   2 150   0   0   0   0  Mango_Fresh
  [11]   0   0   0   0   0   1   0   0   0   0   0 125   0   0   0  Mango_Rotten
  [12]   0   0   0   0   0   0   0   0   0   0   0   0 130   0   0  Orange_Formalin-mixed
  [13]   0   0   0   0   0   0   0   0   0   0   0   0   3 148   0  Orange_Fresh
  [14]   0   0   1   0   0   0   0   0   0   0   0   0   0   1 130  Orange_Rotten
```

</details>

**Evaluation limits.** The baseline test errors informed optimization. SHA-256 checks also found 35 test images identical to training files and 3 identical to validation files, plus 18 validation images matching training files. The scores above include these files. A stronger follow-up would group duplicates and photos of the same specimen before splitting, tune on validation data, then evaluate once on a new held-out set.

## Repository layout

```text
GoogLeNet-Fruit-Classification/
├── README.md
├── README_zh.md
├── model.py
├── mean_std.py
├── model_train.py
├── model_test.py
├── predict.py
├── classes.json
├── mean_std.json
├── model/
│   └── model.pth
└── assets/
    ├── fruits360.png
    ├── fruitvision_baseline.png
    └── fruitvision_optimized.png
```

The repository ships the optimized model and its preprocessing files. The three plots use the original checkpoint histories. The earlier weights, full checkpoints and datasets stay local.

## Dataset sources and acknowledgments

**Fruits-360 · Experiment 1.** Thank you to Mihai Oltean for photographing fruit from multiple angles and sharing the collection. I selected five classes from the 100 × 100 release: Apple Red 1, Banana 1, Grape White 1, Orange 1 and Pear 1. [Official repository](https://github.com/fruits-360/fruits-360-100x100) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

**FruitVision V2 · Experiments 2 and 3.** Thank you to Md Hasan Imam Bijoy, Syeda Zarin Tasnim, Syed Ali Awsaf and Md Zahid Hasan for collecting, labeling and sharing the images. Their condition labels made it possible to distinguish errors in fruit identification from errors in condition recognition. [Project on GitHub](https://github.com/HiBijoy143/FruitVision-Dataset) · [Mendeley Data, 2025](https://data.mendeley.com/datasets/xkbjx8959c/2) · [DOI 10.17632/xkbjx8959c.2](https://doi.org/10.17632/xkbjx8959c.2) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)

## Reproduce the FruitVision split

Download [FruitVision V2](https://data.mendeley.com/datasets/xkbjx8959c/2). Extract only the 10,154 original images under `FruitsData2/Fruits Original/<fruit>/<condition>/`. Excluding pre-generated augmentations avoids putting transformed copies into different splits.

Save the following as `prepare_split.py` in the repository root and run it once with empty output directories. A single seeded generator shuffles sorted filenames within each class in [classes.json](classes.json) order. This reproduces the local test filenames for all 15 classes.

```python
import json
import random
from pathlib import Path
from shutil import copy2

root = Path("FruitsData2")
classes = json.loads(Path("classes.json").read_text(encoding="utf-8"))
rng = random.Random(42)
for split in ("Training", "Test"):
    if any((root / split).glob("*")):
        raise FileExistsError(f"Expected an empty directory: {root / split}")

for label in classes:
    fruit, condition = label.split("_", 1)
    source = root / "Fruits Original" / fruit / condition
    images = sorted(p for p in source.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    rng.shuffle(images)
    cut = len(images) * 8 // 10
    for split, files in (("Training", images[:cut]), ("Test", images[cut:])):
        target = root / split / label
        target.mkdir(parents=True, exist_ok=True)
        for image in files:
            copy2(image, target / image.name)
```

The class-wise 80/20 split produces 8,119 files in `Training/` and 2,035 in `Test/`. [mean_std.py](mean_std.py) and [model_train.py](model_train.py) share a second, random split of Training (PyTorch seed 42): 6,495 for fitting and 1,624 for validation. Only the fitting subset contributes to RGB statistics.

## Evaluate or train

After setting up the prediction environment, prepare the data and evaluate the bundled weights first. Skip the first command if the split already exists.

```bash
python prepare_split.py
python model_test.py
```

For a fresh run, use a separate clone or back up `model/model.pth`, `mean_std.json` and `classes.json`. Training updates these files. Move any existing `model/last_checkpoint.pth` aside to start from epoch 1.

```bash
python -m pip install matplotlib pandas torchsummary
python mean_std.py
python model_train.py
python model_test.py
```

Training uses batches of 32 and cross-entropy loss. Each epoch saves the latest training state. Run `python model_train.py` again to resume with the same data and settings. The highest validation accuracy selects `model/model.pth`. Random initialization and augmentation can change the exact scores across runs.
