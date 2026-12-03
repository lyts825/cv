# 实验六　Inception-v3 与迁移学习

实验日期为 2026 年 12 月 3 日。实验内容沿用参考目录的两部分。先用 ImageNet 预训练的 Inception-v3 做服饰分类，再与随机初始化的同结构模型比较。[参考实验六](https://github.com/Guyudong1/CV_exp/tree/68ae1f5fa7cbb6b1cf96a981f35f46681357975d/6th.exp)

## 一、实验目的

观察 Inception 模块如何提取不同尺度的图像特征。用两组测试曲线比较两种初始化方案在少量标注样本下的学习过程。

## 二、实验内容

### 1. 准备数据

Fashion-MNIST 的官方训练集包含 60,000 张图像，测试集包含 10,000 张。图像均为 `28×28` 的单通道服饰图像，共 10 类。用种子 `42` 从两份数据中分别抽取 10%，每个集合内无放回。得到 6000 张训练图像和 1000 张测试图像。抽样在训练前完成，两组模型每轮使用同一份训练子集和同一份测试子集。[Fashion-MNIST 官方仓库](https://github.com/zalandoresearch/fashion-mnist)

输入图像经双线性插值放大至 `299×299`，将像素值缩放至 `[-1, 1]`，再把灰度通道复制为 3 个通道。两组使用相同的预处理流程。

### 2. 构建模型

Inception-v3 在部分模块中并行应用卷积和池化，再沿通道拼接各分支的输出。例如，`Mixed_5b` 将 `1×1` 卷积、`5×5` 卷积、两层 `3×3` 卷积和池化分支的结果拼接为 `256×35×35`。模型也将部分大卷积分解成一串较小的卷积，例如将 `7×7` 卷积分解为 `1×7` 和 `7×1`，以减少计算量。[Torchvision 模型实现](https://github.com/pytorch/vision/blob/v0.29.0/torchvision/models/inception.py)

| 阶段 | 单张图像的输出形状 |
| --- | --- |
| 输入 | `3×299×299` |
| 第二次最大池化 | `192×35×35` |
| `Mixed_5d` | `288×35×35` |
| `Mixed_6e` | `768×17×17` |
| `Mixed_7c` | `2048×8×8` |
| 全局平均池化 | `2048×1×1` |
| 主分类器 | `10` |

两组将主分类器替换为 `2048 → 10` 的全连接层。参考代码只用主分类器的输出计算损失，因此本实验关闭辅助分类器。两组各有 21,806,058 个可训练参数。各阶段形状由脚本执行一次前向传播后记录。[模型结构摘要](result/model_structure.txt)

### 3. 训练与测试

| 训练方案 | 特征提取层初始权重 | Adam 学习率 |
| --- | --- | ---: |
| 迁移学习 | ImageNet-1K 预训练权重 | `1e-4` |
| 从头训练 | 随机初始化 | `1e-3` |

两组均更新全部参数，批量大小为 16，各训练 10 轮。训练时打乱样本顺序。每批根据主分类器输出计算交叉熵并更新参数。每轮结束后切换到评估模式，按图像数计算平均交叉熵和准确率。训练准确率汇总每批参数更新前的预测。

训练使用 NVIDIA GeForce RTX 4090 Laptop GPU 和 BF16 自动混合精度。软件环境为 Python `3.12.13`、PyTorch `2.14.0+cu126` 和 torchvision `0.29.0+cu126`。[运行配置](result/summary.json)

## 三、实验结果与分析

### 1. 预训练模型

![ImageNet 预训练模型的测试损失和准确率曲线](result/pretrained.png)

首轮测试准确率为 89.40%，第 3 轮达到 91.30%。之后测试准确率有所波动，第 8 轮回落至 90.00%。末轮达到本组最高的 93.70%，即 1000 张测试图像中正确分类了 937 张。末轮平均交叉熵为 `0.2610`，也是本组最低值。

### 2. 两组训练对比

![ImageNet 预训练与随机初始化的测试曲线](result/comparison.png)

| 训练方案 | 首轮测试准确率 | 末轮测试准确率 | 末轮测试损失 | 最高测试准确率 |
| --- | ---: | ---: | ---: | ---: |
| 迁移学习 | 89.40% | **93.70%** | 0.2610 | 93.70%（第 10 轮） |
| 从头训练 | 80.60% | **86.00%** | 0.4070 | 87.00%（第 9 轮） |

预训练组第 1 轮领先 8.80 个百分点，末轮领先 7.70 个百分点，末轮多正确分类 77 张图像。随机初始化组的最低测试损失出现在第 8 轮，为 `0.3443`。第 9 轮测试准确率达到该组最高值，但测试损失升至 `0.3674`。[逐轮数据](result/history.csv)

## 四、实验总结

本次抽样中，ImageNet 预训练方案在前期就取得了较高的测试准确率，10 轮内始终领先。两组沿用参考实验各自的学习率，比较结果反映整套训练配置的差异。准确率只看预测类别是否正确，交叉熵还会随模型给真实类别的概率而变化，因此两个指标的最佳轮次可能不同。

## 复现

在仓库根目录用 Windows PowerShell 创建 Python 3.12 环境并运行实验。

```powershell
py -3.12 -m venv .venv-exp6/runtime
.\.venv-exp6\runtime\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-exp6\runtime\Scripts\python.exe -m pip install -r exp6/requirements.txt
.\.venv-exp6\runtime\Scripts\python.exe exp6/experiment.py
```

本地已有上述环境时，直接运行最后一条命令。首次运行会下载 Fashion-MNIST 和预训练权重，后续复用 `exp6/.local` 里的缓存。支持 BF16 的 CUDA 设备默认启用 BF16 自动混合精度。用 `--fp32` 可改用 FP32。CPU 环境可将 PyTorch 安装索引改为 `https://download.pytorch.org/whl/cpu`，再用 `--device cpu` 运行。

默认运行两组并把结果写到 `exp6/result`。用 `--output-dir exp6/.local/replay` 可以保留已有结果。打开 Notebook 时选择上述环境的 Python 内核，两份 Notebook 默认展示完整实验结果。将 `RETRAIN` 改为 `True` 可在 Notebook 内重新训练。

- [预训练模型 Notebook](code1.ipynb)
- [两组对比 Notebook](code2.ipynb)
- [实验脚本](experiment.py)
