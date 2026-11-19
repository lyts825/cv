# 实验五　卷积神经网络

实验日期为 2026 年 11 月 19 日。

实验过程和结果见 [Notebook](code.ipynb)，网络的训练和评估由 [实验脚本](experiment.py) 完成。网络结构和训练参数沿用参考实验。[参考实验五](https://github.com/Guyudong1/CV_exp/tree/4c9065cd21ffcdac8e11519fcc384ae94cccabe5/5th.exp)

## 一、实验目的

在 MNIST 上训练 LeNet 风格的卷积神经网络（CNN），理解卷积层、平均池化层和全连接层在手写数字分类中的作用。通过训练曲线和混淆矩阵评估分类结果，再查看四组中间层特征图，观察同一张图像在卷积和池化后发生的变化。

## 二、实验内容

### 1. 准备实验环境

用 PyTorch 搭建网络并训练，用 torchvision 加载 MNIST，用 NumPy 统计混淆矩阵，用 Matplotlib 绘图。完整训练在 Windows 上完成，使用 Python `3.12.10`、PyTorch `2.14.0+cu126`、torchvision `0.29.0+cu126` 和 NVIDIA GeForce RTX 4090 Laptop GPU。[实验依赖](requirements.txt)

### 2. 设置超参数和设备

批量大小设为 512，训练 30 轮。优化器使用 Adam，学习率为 `0.01`。随机种子设为 `2026`。脚本优先使用 CUDA，也可指定 CPU。本次训练启用了确定性算法，CUDA 卷积和矩阵乘法使用 IEEE FP32 精度。[训练配置](result/summary.json)

### 3. 加载 MNIST

使用 MNIST 官方划分，训练集包含 60,000 张图像，测试集包含 10,000 张图像。每张图像是 `28×28` 的灰度图，标签为 0 至 9。加载后添加单通道维度，再将像素值除以 255，缩放到 `[0, 1]`。训练集每轮打乱，测试集按原顺序读取。

### 4. 构建 LeNet 网络

特征提取分为两组，每组依次做卷积、Sigmoid 激活和平均池化。第一层卷积在输入四周填充 2 个像素，保持 `28×28` 的空间尺寸。第二层卷积不填充，将 `14×14` 的特征图缩为 `10×10`。

| 层 | 操作 | 单张图像的输出形状 |
| --- | --- | --- |
| Conv1 | `5×5` 卷积，填充 2，Sigmoid | `6×28×28` |
| Pool1 | `2×2` 平均池化，步长 2 | `6×14×14` |
| Conv2 | `5×5` 卷积，无填充，Sigmoid | `16×10×10` |
| Pool2 | `2×2` 平均池化，步长 2 | `16×5×5` |
| FC1 | 展平为 400 个值，全连接，Sigmoid | `120` |
| FC2 | 全连接，Sigmoid | `84` |
| 分类层 | 全连接 | `10` |

第二次池化输出 `16×5×5` 的特征。将其展平后，依次通过三个全连接层。模型共有 61,706 个可训练参数，分类层输出 10 个类别分数（logits）。

### 5. 训练与测试

每批先清空上一次计算的梯度，再根据 logits 和标签计算交叉熵。调用 `loss.backward()` 计算梯度，随后用 Adam 更新参数。

```python
optimizer.zero_grad(set_to_none=True)
logits = model(images)
loss = F.cross_entropy(logits, labels)
loss.backward()
optimizer.step()
```

训练准确率汇总每批更新参数前的预测。每轮结束后切换到评估模式，用分数最高的类别作为预测标签。训练损失和测试损失都按样本数加权，末批按实际样本数计入。训练结束后，保存第 30 轮权重，并将该轮的真实标签和预测类别汇总为混淆矩阵。[末轮模型权重](result/model.pth)

### 6. 提取中间层特征图

将测试集索引 `0` 的图像输入末轮模型，读取两次卷积经 Sigmoid 激活后的输出及对应的池化结果。该图像的真实类别和预测类别都是 7。每组特征图都附有原始图像，所有通道采用 `[0, 1]` 的固定灰度范围。

## 三、实验结果与分析

### 1. 训练曲线与分类准确率

![30 轮训练和测试的交叉熵与准确率](result/loss_acc_curve.png)

| 轮次 | 训练损失 | 在线训练准确率 | 测试损失 | 测试准确率 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.304159 | 10.90% | 2.301520 | 11.35% |
| 5 | 1.050262 | 63.17% | 0.362351 | 88.13% |
| 11 | 0.060979 | 98.09% | 0.054908 | 98.33% |
| 25 | 0.025209 | 99.13% | 0.036246 | 98.89% |
| 30 | 0.017784 | 99.42% | 0.037054 | **98.93%** |

前 3 轮的测试准确率均为 11.35%。第 4 至第 6 轮，测试准确率从 32.14% 升至 95.55%，交叉熵从 `1.939754` 降至 `0.145031`。第 11 轮起，测试准确率保持在 98% 以上。第 25 轮的测试损失最低，第 30 轮的测试准确率最高。后期准确率变化较小，测试损失仍有波动。[逐轮数据](result/history.csv)

### 2. 混淆矩阵与错分样本

![末轮模型在 MNIST 官方测试集上的混淆矩阵](result/confusion_matrix.png)

矩阵的行对应真实数字，列对应预测数字。对角线上的 9893 张图像分类正确，其余 107 张分布在非对角线。数字 5 的召回率最低，892 张图像中正确识别了 876 张，召回率为 98.21%。次数最多的错分是 `5 → 3` 和 `9 → 8`，各 6 张。[矩阵数据](result/confusion_matrix.csv)

### 3. 卷积与池化后的特征图

![第一次卷积经 Sigmoid 激活后的 6 个通道](result/conv1_feature.png)

![第一次平均池化后的 6 个通道](result/pool1_feature.png)

第 1 层卷积的多个通道在横画和斜画两侧产生不同的响应。第一次池化将边长从 28 减到 14。池化图中的像素块更粗，仍可辨认横画和斜画的走向。

![第二次卷积经 Sigmoid 激活后的 16 个通道](result/conv2_feature.png)

![第二次平均池化后的 16 个通道](result/pool2_feature.png)

第 2 层卷积的 16 个通道中，编号为 2、7 和 9 的通道在不同位置呈现明显的明暗差异。其余通道在这张图像上的最大激活值均低于 `1/255`。第二次池化将各通道缩为 `5×5`，明暗区域由更少的像素表示。

## 四、实验总结与心得

用固定灰度范围绘图，可以直接比较通道间的响应。如果每个通道单独缩放灰度，较弱的响应也可能显得很突出。若要判断某个通道是否对一类数字有稳定响应，需要比较同类和不同类的多张图像。

## 附录　复现方法

使用 Python 3.12，在仓库根目录运行以下 PowerShell 命令。已有实验四的 Python 环境也可直接运行，其中 PyTorch 和 torchvision 的版本相同。

```powershell
python -m venv .venv-exp5
.\.venv-exp5\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-exp5\Scripts\python.exe -m pip install -r exp5/requirements.txt
.\.venv-exp5\Scripts\python.exe exp5/experiment.py
```

上面的安装命令适用于支持 CUDA 12.6 的 NVIDIA 环境。使用 CPU 时，将 PyTorch 安装命令中的索引改为 `https://download.pytorch.org/whl/cpu`，运行脚本时加上 `--device cpu`。[PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)

首次运行会下载 MNIST 到 `exp5/.local/data`。可用 `--data-dir exp4/.local/data` 复用实验四的数据。默认写入 `exp5/result`。用 `--output-dir exp5/.local/rerun` 可将重新训练的结果写入本地目录。

在 Jupyter 中选择安装上述依赖的 Python 内核，从仓库根目录或 `exp5` 目录运行 Notebook。Notebook 默认读取交付的权重和图表，并用权重重新提取示例特征。将 `RETRAIN` 设为 `True` 后会重新训练，并把结果写到 `exp5/.local/notebook_result`。
