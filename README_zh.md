[English](README.md) | [中文](README_zh.md)

# GoogLeNet · 水果品质分类

用 PyTorch 从零实现 GoogLeNet。在同一批 2,035 张 FruitVision 测试图上，**15 类准确率从 84.96% 提升至 97.69%**。总错误数减少了 259 次，其中 233 次来自同种水果内部的状态误判减少。

> 以上成绩来自原始划分。事后文件审计发现，38 张测试图与其他子集中的图片完全重复。模型根据图像预测数据集标签，包括 `Formalin-mixed`，无法据此判定化学成分或食用安全性。

## 运行单图预测

建议使用 Python 3.11 或 3.12，在终端执行以下命令。仓库已包含权重、RGB 统计量和有序类别表，只需提供自己的图片。

```bash
git clone https://github.com/TOMZhou0506/GoogLeNet-Fruit-Classification.git
cd GoogLeNet-Fruit-Classification
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision pillow numpy
python predict.py --image "/path/to/your/apple.jpg"
```

在 Windows PowerShell 中，将激活命令替换为 `.\.venv\Scripts\Activate.ps1`。使用 NVIDIA 显卡时，请按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 选择匹配的 torch 和 torchvision 安装命令。设备优先级为 CUDA → Apple MPS → CPU。

[predict.py](predict.py) 根据 EXIF 校正方向，转换为 RGB，缩放至 224 × 224，再用训练统计量标准化。脚本对 15 个 Softmax 分数排序，输出前三名。以下为一张测试图的实际输出。

```text
1. Apple_Fresh: 98.62%
2. Apple_Formalin-mixed: 1.35%
3. Apple_Rotten: 0.02%
```

## 实验总览

| 实验 | 类别数 | 训练轮数 | 最终训练准确率 | 最佳验证准确率（轮次） | 测试准确率 |
|---|---:|---:|---:|---:|---:|
| Fruits-360 | 5 | 20 | 100% | 100% (2) | — |
| FruitVision · Baseline | 15 | 20 | 83.39% | 86.08% (20) | 84.96% |
| FruitVision · Optimized | 15 | 30 | 99.40% | 97.91% (28) | 97.69% |

轮次从 1 开始。实验一未报告测试成绩。两次 FruitVision 实验使用相同的类别、训练与验证索引及测试集，适合直接对比。

### 1 · 问题：验证集过于容易

从猫狗二分类练习转向多类别水果识别，是为了观察网络能够学会区分哪些视觉差异。我在 [model.py](model.py) 中参考 [GoogLeNet 原论文](https://arxiv.org/abs/1409.4842) 实现了九个 Inception 模块。每个模块沿通道维度拼接四条分支的输出。

```text
RGB → stem → Inception × 2 → pool → Inception × 5 → pool → Inception × 2
    → global average pooling → flatten → dropout → linear (1024 → 15)

Inception:  1×1  |  1×1 → 3×3  |  1×1 → 5×5  |  3×3 max pool → 1×1
```

大卷积核前的 1×1 卷积先压缩通道数，减少计算量。全局平均池化将每张最终特征图压缩成一个数。上图展示的是优化版分类器。

![Fruits-360 训练与验证曲线](assets/fruits360.png)

[Fruits-360](https://github.com/fruits-360/fruits-360-100x100) 随机划分后有 1,954 张训练图和 489 张验证图。验证准确率在第 2 轮达到 100%，训练准确率在第 3 轮达到 100%。随后两项损失按四位小数显示为 0.0000。

同一水果在转盘上的相邻帧可能被随机分到不同子集。纯白背景也让轮廓更容易提取。这两点都可能抬高验证成绩。要判断模型能否泛化，还需用未见过的水果个体和不同背景验证。

### 2 · 诊断：哪些类别容易混淆？

FruitVision 包含自然光与室内光下的手机实拍照片。苹果、香蕉、葡萄、芒果和橙子各有三种状态标签：Fresh（新鲜）、Rotten（腐烂）和 Formalin-mixed（福尔马林处理）。基线模型识别水果种类的表现明显好于区分状态。

![FruitVision 基线训练与验证曲线](assets/fruitvision_baseline.png)

20 轮内，训练损失从 2.9534 降到 0.4041，验证损失从 1.0420 降到 0.3719。验证准确率在最后一轮最高。混淆矩阵进一步定位了问题：**306 次错误中有 275 次（89.9%）**识别对了水果种类，却分错了状态。

在 Apple Silicon M2 上，我启用 MPS 进行 GPU 训练。为了避开 MPS 不支持的 float64 运算，训练循环用 `.item()` 取出计数标量，再在 Python 中计算准确率。

### 3 · 优化：同时调整三项策略

1. **网络结构。** 用 `BasicConv2d` 封装无偏置卷积、BatchNorm2d 和 ReLU，在分类层前加入 `Dropout(0.4)`，对池化后的特征进行正则化。
2. **学习率与轮次。** 使用 Adam 训练 30 轮，通过 `CosineAnnealingLR` 在一个周期内将学习率从 0.001 降至 0.00001。
3. **数据增强。** 亮度和色彩扰动可能掩盖表面光泽或变色线索，因此移除 `ColorJitter`，保留随机裁剪缩放和水平翻转。

![FruitVision 优化版训练与验证曲线](assets/fruitvision_optimized.png)

第 20 轮时，优化版验证准确率已达到 94.33%，比基线高 8.25 个百分点。第 28 轮达到峰值 97.91%，第 30 轮结束时为 97.60%。最终训练和验证损失分别为 0.0210 和 0.0748。各项改动的独立贡献仍需消融实验验证。

### 4 · 验证：按错误类型比较测试结果

| 指标 | 基线版 | 优化版 |
|---|---:|---:|
| 15 类准确率 | 84.96% (1,729/2,035) | **97.69% (1,988/2,035)** |
| 水果大类准确率（忽略状态） | 98.48% (2,004/2,035) | 99.75% (2,030/2,035) |
| 水果种类错误 | 31 | 5 |
| 同种水果状态错误 | 275 | 42 |
| 总错误数 | 306 | 47 |

**混淆矩阵节选。** 每行对应同一批 153 张真实标签为 `Apple_Fresh` 的图片。各列为预测数量，最后一列合并所有非苹果预测。

| 实验 | Apple_Fresh | Apple_Rotten | Apple_Formalin-mixed | 其他水果 |
|---|---:|---:|---:|---:|
| Baseline | 84 | 34 | 31 | 4 |
| Optimized | 141 | 0 | 12 | 0 |

该类召回率从 **54.90% 提升至 92.16%**。剩下的 12 张新鲜苹果全部被判为 Apple_Formalin-mixed。反向误判有 6 张。这两种错误合计占全部错误的 38.3%（18/47）。

<details>
<summary>优化版完整混淆矩阵 · CPU 实测 · 行为真实类别，列为预测类别</summary>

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

**评估边界。** 基线测试集的错误分析参与了优化决策。SHA-256 核对还发现，35 张测试图与训练图完全相同，3 张测试图与验证图完全相同，另有 18 张验证图与训练图完全相同。上表保留包含这些图片的原始成绩。后续可先将重复图和同一水果个体的照片分组再划分数据，用验证集调参，最后在新留出的独立测试集上评估一次。

## 仓库结构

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

仓库提供优化版权重及其预处理配置。三张曲线来自各次实验的原始断点记录。早期权重、完整断点和数据集保存在本地。

## 数据来源与致谢

**Fruits-360 · 实验一。** 感谢 Mihai Oltean 从多个角度拍摄水果并公开分享数据。本项目从 100 × 100 版本中选取了五个类别：Apple Red 1、Banana 1、Grape White 1、Orange 1 和 Pear 1。[官方仓库](https://github.com/fruits-360/fruits-360-100x100) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

**FruitVision V2 · 实验二与实验三。** 感谢 Md Hasan Imam Bijoy、Syeda Zarin Tasnim、Syed Ali Awsaf 和 Md Zahid Hasan 采集、标注并分享这些图片。借助他们提供的状态标签，本项目得以分别分析水果种类识别错误和同种水果的状态识别错误。[GitHub 项目主页](https://github.com/HiBijoy143/FruitVision-Dataset) · [Mendeley Data，2025 年](https://data.mendeley.com/datasets/xkbjx8959c/2) · [DOI 10.17632/xkbjx8959c.2](https://doi.org/10.17632/xkbjx8959c.2) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)

## 复现 FruitVision 数据划分

下载 [FruitVision V2](https://data.mendeley.com/datasets/xkbjx8959c/2)。仅将 10,154 张原图解压至 `FruitsData2/Fruits Original/<fruit>/<condition>/`。排除预先生成的增强图片，可避免同一原图的增强版本散落到不同子集。

将下列代码保存为仓库根目录的 `prepare_split.py`，在输出目录为空时运行一次。按 [classes.json](classes.json) 的顺序遍历类别，所有类别共用同一个固定种子的随机数生成器，逐类打乱已排序的文件名。已核对 15 类测试文件名与本地实验一致。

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

按类别分层约 80/20 划分后，`Training/` 有 8,119 张，`Test/` 有 2,035 张。[mean_std.py](mean_std.py) 和 [model_train.py](model_train.py) 对 Training 共用第二次随机划分（PyTorch 种子 42），其中 6,495 张用于训练，1,624 张用于验证。仅用实际训练子集计算 RGB 统计量。

## 评估或训练

配置好前面的推理环境后，先准备数据并评估仓库自带权重。已有划分时跳过第一条命令。

```bash
python prepare_split.py
python model_test.py
```

从头训练时，请使用单独的仓库副本，或先备份 `model/model.pth`、`mean_std.json` 和 `classes.json`。训练流程会更新这些文件。若已有 `model/last_checkpoint.pth`，先将其移出才能从第 1 轮开始。

```bash
python -m pip install matplotlib pandas torchsummary
python mean_std.py
python model_train.py
python model_test.py
```

训练使用批量大小 32 和交叉熵损失。每轮结束保存最新训练状态。保持数据与配置一致，再次执行 `python model_train.py` 即可续训。验证准确率最高的权重保存至 `model/model.pth`。随机初始化和随机增强会使不同训练的具体成绩有所变化。
