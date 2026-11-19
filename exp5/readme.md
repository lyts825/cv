# 实验五　卷积神经网络

实验日期为 2026 年 11 月 19 日。

在 MNIST 上训练 LeNet 风格的卷积神经网络（CNN），观察卷积、激活和池化如何改变特征图，并用测试准确率和混淆矩阵评估分类结果。网络结构和训练参数沿用参考实验。[参考实验五](https://github.com/Guyudong1/CV_exp/tree/4c9065cd21ffcdac8e11519fcc384ae94cccabe5/5th.exp)

## 数据与模型

使用 MNIST 官方划分。训练集有 60,000 张图像，测试集有 10,000 张图像。输入是 `28×28` 的单通道灰度图，像素值除以 255 后落在 `[0, 1]`。训练集每轮打乱，测试集按原顺序读取。

| 层 | 操作 | 单张图像的输出形状 |
| --- | --- | --- |
| Conv1 | `5×5` 卷积，填充 2，Sigmoid | `6×28×28` |
| Pool1 | `2×2` 平均池化，步长 2 | `6×14×14` |
| Conv2 | `5×5` 卷积，无填充，Sigmoid | `16×10×10` |
| Pool2 | `2×2` 平均池化，步长 2 | `16×5×5` |
| FC1 | 展平为 400 个值，全连接，Sigmoid | `120` |
| FC2 | 全连接，Sigmoid | `84` |
| 分类层 | 全连接 | `10` |

模型共有 61,706 个可训练参数。分类层输出 10 个类别分数（logits）。交叉熵直接接收 logits 和真实标签，预测类别取分数最高的下标。

## 训练与评估

使用 Adam，学习率为 `0.01`，批量大小为 512，随机种子为 `2026`，共训练 30 轮。每批前向计算交叉熵，再反向传播并更新参数。训练指标汇总各批更新前的预测。每轮结束时，在评估模式下遍历整个测试集。训练损失和测试损失均按样本数加权，包含不足 512 张的末批。

完整训练使用 Windows、Python `3.12.10`、PyTorch `2.14.0+cu126`、torchvision `0.29.0+cu126` 和 NVIDIA GeForce RTX 4090 Laptop GPU。PyTorch 启用确定性算法，CUDA 卷积和矩阵乘法使用 IEEE FP32 精度。[训练配置与汇总](result/summary.json)

## 实验结果

### 损失与准确率

![30 轮训练和测试的交叉熵与准确率](result/loss_acc_curve.png)

前 3 轮的测试准确率为 11.35%。第 5 轮升到 88.13%，第 11 轮达到 98.33%。末轮在线训练准确率为 99.42%，训练损失为 `0.017784`。末轮测试准确率为 **98.93%**，测试损失为 `0.037054`。测试损失在后期仍有波动。交付权重固定取第 30 轮，测试集用于记录每轮指标。[逐轮数据](result/history.csv)

### 混淆矩阵

![末轮模型在 MNIST 官方测试集上的混淆矩阵](result/confusion_matrix.png)

矩阵的行是真实数字，列是预测数字。对角线合计 9893 张，非对角线合计 107 张。数字 5 的召回率最低，为 98.21%（876 / 892）。出现次数最多的两种错分是 `5 → 3` 和 `9 → 8`，各有 6 张。[矩阵数据](result/confusion_matrix.csv)

### 四层特征图

选取测试集索引 `0`，真实类别和预测类别都是 7。每张图均附原始输入，灰度范围统一为 `[0, 1]`。Conv1 和 Conv2 显示 Sigmoid 之后的激活值。

![第一次卷积经 Sigmoid 激活后的 6 个通道](result/conv1_feature.png)

![第一次平均池化后的 6 个通道](result/pool1_feature.png)

Conv1 的多个通道在横画和斜画两侧呈现不同的明暗响应。Pool1 在每个通道上取 `2×2` 区域的均值，把边长从 28 减到 14。池化后仍能辨认该样本的笔画走向。

![第二次卷积经 Sigmoid 激活后的 16 个通道](result/conv2_feature.png)

![第二次平均池化后的 16 个通道](result/pool2_feature.png)

Conv2 把通道数从 6 增到 16。对这个样本，第 2、7 和 9 号通道呈现明显的空间差异，其余通道的最大激活值低于 `1/255`。Pool2 把边长从 10 减到 5。这个样本的特征图反映了当前输入下各通道的响应，通道对其他数字的响应需要用更多样本评估。

## 复现

使用 Python 3.12，在仓库根目录运行以下 PowerShell 命令。已有实验四的 Python 环境也可直接运行，其中 PyTorch 和 torchvision 的版本相同。

```powershell
python -m venv .venv-exp5
.\.venv-exp5\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-exp5\Scripts\python.exe -m pip install -r exp5/requirements.txt
.\.venv-exp5\Scripts\python.exe exp5/experiment.py
```

上面的安装命令适用于支持 CUDA 12.6 的 NVIDIA 环境。使用 CPU 时，将 PyTorch 安装命令中的索引改为 `https://download.pytorch.org/whl/cpu`，运行脚本时加上 `--device cpu`。[PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)

首次运行会下载 MNIST 到 `exp5/.local/data`。可用 `--data-dir exp4/.local/data` 复用实验四的数据。默认写入 `exp5/result`。用 `--output-dir exp5/.local/rerun` 可将重新训练的结果写入本地目录。

在 Jupyter 中选择安装上述依赖的 Python 内核，从仓库根目录或 `exp5` 目录运行 [实验 Notebook](code.ipynb)。Notebook 默认读取交付的权重和图表，并用权重重新提取示例特征。将 `RETRAIN` 设为 `True` 后会重新训练，并把结果写到 `exp5/.local/notebook_result`。[可运行源码](experiment.py) · [末轮模型权重](result/model.pth)
