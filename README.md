# 计算机视觉实验

本仓库记录计算机视觉实验内容。

## 实验一：开发库环境验证

检查 PyTorch、OpenCV 和 Scikit-learn 的导入及基础功能。以下是实验文档中结果的可视化摘要：

![PyTorch 验证结果截图](exp1/assets/01_pytorch_verification.png)

![OpenCV 验证结果截图](exp1/assets/02_opencv_verification.png)

![Scikit-learn 验证结果截图](exp1/assets/03_sklearn_verification.png)

![综合验证结果截图](exp1/assets/04_all_packages_verification.png)

详细实验过程与分析见 [实验一说明](exp1/readme.md)。验证结果以 PNG 图片形式展示。

## 实验二：图像增强

对一张 `1080×1578` 的图片进行颜色转换、加噪和滤波，并用 NumPy 实现彩色中值滤波。

![两类噪声与三种滤波的结果对比](exp2/result/filter_results_2x3.png)

这组实验中，椒盐噪声用中值滤波效果最好，高斯噪声用均值滤波的指标最高。手动中值与 OpenCV 的结果完全一致。

- [实验二报告](exp2/readme.md)
- [实验 Notebook](exp2/code.ipynb)
- [可运行源码](exp2/experiment.py)
- [实验指标](exp2/result/metrics.csv)

在仓库根目录运行（Python 3.12，Windows PowerShell）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r exp2/requirements.txt
.\.venv\Scripts\python.exe exp2/experiment.py
```

## 实验三：图像关键点检测及图像拼接

使用给定的 `3268×5765` 插画裁出重叠视图，分别模拟尺寸、亮度和透视变化。用 SIFT 检测关键点，经 FLANN 匹配和 RANSAC 单应估计后，将图像对齐，再补偿亮度并羽化融合。

![四组关键点匹配与图像拼接结果](exp3/result/overview.png)

四组实验的角点 RMSE 均低于 `0.33 px`。亮度变化组的重叠 MAE 经补偿后从 `38.147` 降至 `0.270`。结果来自同图模拟实验，指标定义与适用范围见报告。

- [实验三报告](exp3/readme.md)
- [实验 Notebook](exp3/code.ipynb)
- [可运行源码](exp3/experiment.py)
- [实验指标](exp3/result/metrics.csv)

在仓库根目录运行（复用前文创建的 `.venv`）：

```powershell
.\.venv\Scripts\python.exe -m pip install -r exp3/requirements.txt
.\.venv\Scripts\python.exe exp3/experiment.py
```

## 实验四：多层感知机

在 MNIST 的 60,000 张训练图像上分别训练基础 MLP 和改进 MLP，各训练 10 轮。基础模型使用 `784 → 128 → 10`、ReLU 和 SGD。改进模型使用 `784 → 256 → 128 → 64 → 10`、BatchNorm、GELU、Dropout 和 Adam。

![基础模型与改进模型的训练损失和测试准确率](exp4/result/comparison.png)

在 10,000 张测试图像上，基础模型的准确率为 90.37%，改进模型为 98.01%。改进模型高出 7.64 个百分点，少错分 764 张图像。

- [实验四报告](exp4/readme.md)
- [基础模型 Notebook](exp4/code.ipynb)
- [改进模型 Notebook](exp4/code+.ipynb)
- [可运行源码](exp4/experiment.py)
- [实验指标](exp4/result/metrics.csv)

在仓库根目录用 Windows PowerShell 创建 Python 3.12 虚拟环境，再安装依赖并运行实验。

```powershell
python -m venv .venv-exp4
.\.venv-exp4\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-exp4\Scripts\python.exe -m pip install -r exp4/requirements.txt
.\.venv-exp4\Scripts\python.exe exp4/experiment.py
```

上述安装命令适用于支持 CUDA 12.6 的 NVIDIA 环境。CPU 环境可将 PyTorch 安装命令中的索引改为 `https://download.pytorch.org/whl/cpu`，然后运行 `exp4/experiment.py --device cpu`。首次运行下载 MNIST 到 `exp4/.local/data`，之后复用缓存。依赖安装方式见 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)。

使用 `--model baseline` 或 `--model improved` 可单独训练一组。两组的训练轮数、批量大小、随机种子和运行环境等公共配置一致时，脚本会生成对比图。从仓库根目录或 `exp4` 目录运行 Notebook，可加载权重并查看结果。将 `RETRAIN` 设为 `True` 可重新训练。

## 实验五　卷积神经网络

在 MNIST 上训练 LeNet 风格的卷积神经网络，共 30 轮。末轮在 10,000 张测试图像上的准确率为 98.93%，正确分类 9893 张。实验还保存了混淆矩阵以及两层卷积和两层平均池化的特征图。

![LeNet 的交叉熵与准确率曲线](exp5/result/loss_acc_curve.png)

- [实验五报告](exp5/readme.md)
- [实验 Notebook](exp5/code.ipynb)
- [可运行源码](exp5/experiment.py)
- [实验指标](exp5/result/summary.json)

## 实验六　Inception-v3 与迁移学习

在 Fashion-MNIST 的固定子集上训练 Inception-v3。用 6000 张图像训练，用 1000 张图像测试。ImageNet 预训练和随机初始化两组各训练 10 轮，末轮测试准确率分别为 93.70% 和 86.00%。

![两组 Inception-v3 的测试损失和准确率](exp6/result/comparison.png)

- [实验六报告](exp6/readme.md)
- [预训练模型 Notebook](exp6/code1.ipynb)
- [两组对比 Notebook](exp6/code2.ipynb)
- [可运行源码](exp6/experiment.py)
- [逐轮指标](exp6/result/history.csv)

在仓库根目录用 PowerShell 创建 Python 3.12 环境并运行实验。已有对应环境时，直接运行最后一条命令。

```powershell
py -3.12 -m venv .venv-exp6/runtime
.\.venv-exp6\runtime\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-exp6\runtime\Scripts\python.exe -m pip install -r exp6/requirements.txt
.\.venv-exp6\runtime\Scripts\python.exe exp6/experiment.py --output-dir exp6/.local/replay
```

首次运行会下载 Fashion-MNIST 和 ImageNet 预训练权重，后续复用 `exp6/.local` 中的缓存。支持 BF16 的 CUDA 设备默认使用 BF16 自动混合精度。加上 `--fp32` 可使用 FP32。CPU 环境可将 PyTorch 安装索引改为 `https://download.pytorch.org/whl/cpu`，运行脚本时加上 `--device cpu`。

示例命令将复现结果写入 `exp6/.local/replay`。从仓库根目录或 `exp6` 目录运行 Notebook 时，选择上述环境的 Python 内核。Notebook 默认读取交付结果。将 `RETRAIN` 设为 `True` 可重新训练。
