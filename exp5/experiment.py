"""在 MNIST 上训练 LeNet 风格的 CNN，并保存分类和特征图结果。"""

import argparse
import csv
import json
import os
from pathlib import Path
import platform

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision
from torchvision.datasets import MNIST

matplotlib.use("Agg")
import matplotlib.pyplot as plt


VERSION = "0.4.0"
ROOT = Path(__file__).resolve().parent
LEARNING_RATE = 0.01


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.classifier = nn.Linear(84, 10)

    def feature_maps(self, x):
        conv1 = torch.sigmoid(self.conv1(x))
        pool1 = F.avg_pool2d(conv1, kernel_size=2, stride=2)
        conv2 = torch.sigmoid(self.conv2(pool1))
        pool2 = F.avg_pool2d(conv2, kernel_size=2, stride=2)
        return {"conv1": conv1, "pool1": pool1, "conv2": conv2, "pool2": pool2}

    def forward(self, x):
        x = self.feature_maps(x)["pool2"].flatten(1)
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return self.classifier(x)


def load_mnist(data_dir, train):
    dataset = MNIST(data_dir, train=train, download=True)
    expected_size = 60_000 if train else 10_000
    if dataset.data.shape != (expected_size, 28, 28) or dataset.targets.shape != (expected_size,):
        raise ValueError(f"MNIST 数据尺寸与官方划分不符：{dataset.data.shape}。")
    images = dataset.data.unsqueeze(1).float().div_(255)
    return TensorDataset(images, dataset.targets)


def train_epoch(model, loader, optimizer, device):
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(labels)
        correct += logits.argmax(1).eq(labels).sum()
    size = len(loader.dataset)
    return loss_sum.item() / size, correct.item() / size


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    predictions = []
    labels = []
    for images, target in loader:
        logits = model(images.to(device, non_blocking=True))
        loss_sum += F.cross_entropy(logits, target.to(device, non_blocking=True), reduction="sum")
        predictions.append(logits.argmax(1))
        labels.append(target)
    targets = torch.cat(labels).numpy()
    predicted = torch.cat(predictions).cpu().numpy()
    matrix = np.bincount(10 * targets + predicted, minlength=100).reshape(10, 10)
    return loss_sum.item() / len(targets), matrix


def save_figure(fig, path):
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_curves(history, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    epochs = [row["epoch"] for row in history]
    axes[0].set(title="Cross-entropy", ylabel="Loss per sample")
    axes[1].set(title="Digit classification", ylabel="Accuracy (%)")
    for split, label, color in (("train", "Train (online)", "#1565a8"), ("test", "Test", "#aa4b09")):
        axes[0].plot(epochs, [r[f"{split}_loss"] for r in history], label=label, color=color, marker=".")
        axes[1].plot(epochs, [100 * r[f"{split}_accuracy"] for r in history], label=label, color=color, marker=".")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.22)
        ax.legend()
    save_figure(fig, output_dir / "loss_acc_curve.png")


def plot_confusion_matrix(matrix, output_dir):
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    threshold = matrix.max() / 2
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if count > threshold else "#172033", fontsize=9)
    ax.set(title=f"MNIST test set | {np.trace(matrix) / matrix.sum():.2%} accuracy",
           xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit")
    fig.colorbar(image, ax=ax, shrink=0.85, label="Samples")
    save_figure(fig, output_dir / "confusion_matrix.png")


@torch.inference_mode()
def plot_feature_maps(model, test_set, device, output_dir):
    model.eval()
    image, label = test_set[0]
    x = image.unsqueeze(0).to(device)
    predicted = int(model(x).argmax(1).item())
    shapes = {}
    for name, features in model.feature_maps(x).items():
        channels = features[0].cpu().numpy()
        count, height, width = channels.shape
        shapes[name] = [count, height, width]
        columns = 4
        rows = (count + columns) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(7, rows * 1.65), layout="constrained")
        fig.suptitle(f"{name} | {count} channels, {height} x {width} | sample 0, true {label}, predicted {predicted}")
        for ax in axes.flat:
            ax.axis("off")
        axes.flat[0].imshow(image[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes.flat[0].set_title("Input", fontsize=9)
        for index, channel in enumerate(channels):
            ax = axes.flat[index + 1]
            ax.imshow(channel, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"Channel {index}", fontsize=9)
        save_figure(fig, output_dir / f"{name}_feature.png")
    return {"index": 0, "true_digit": int(label), "predicted_digit": predicted, "shapes": shapes}


def run_experiment(epochs=30, batch_size=512, seed=2026, device="auto",
                   data_dir=ROOT / ".local" / "data", output_dir=ROOT / "result"):
    if min(epochs, batch_size) < 1:
        raise ValueError("训练轮数和批量大小必须为正整数。")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 无法使用 CUDA。")
    device = torch.device(device)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"

    train_set = load_mnist(data_dir, train=True)
    test_set = load_mnist(data_dir, train=False)
    loader_options = {"batch_size": batch_size, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_set, shuffle=True, generator=torch.Generator().manual_seed(seed),
                              **loader_options)
    test_loader = DataLoader(test_set, shuffle=False, **loader_options)
    model = LeNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []
    print(f"MNIST: train={len(train_set)}, test={len(test_set)}, device={device}", flush=True)
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = train_epoch(model, train_loader, optimizer, device)
        test_loss, matrix = evaluate(model, test_loader, device)
        test_accuracy = float(matrix.trace() / len(test_set))
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "test_loss": test_loss, "test_accuracy": test_accuracy})
        print(f"[{epoch:02d}/{epochs}] train_loss={train_loss:.6f} train_acc={train_accuracy:.2%} "
              f"test_loss={test_loss:.6f} test_acc={test_accuracy:.2%}", flush=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_curves(history, output_dir)
    plot_confusion_matrix(matrix, output_dir)
    sample = plot_feature_maps(model, test_set, device, output_dir)
    with (output_dir / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (output_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *range(10)])
        writer.writerows([digit, *counts] for digit, counts in enumerate(matrix.tolist()))
    torch.save(model.state_dict(), output_dir / "model.pth")

    summary = {
        "version": VERSION, "model": "LeNet", "parameters": sum(p.numel() for p in model.parameters()),
        "settings": {"epochs": epochs, "batch_size": batch_size, "seed": seed,
                     "optimizer": "Adam", "learning_rate": LEARNING_RATE},
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "torch": torch.__version__, "torchvision": torchvision.__version__,
                        "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                        "device": str(device), "cuda": torch.version.cuda if device.type == "cuda" else None,
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "dataset": {"train_size": len(train_set), "test_size": len(test_set)},
        "final_epoch": {**history[-1], "correct": int(matrix.trace()),
                        "incorrect": len(test_set) - int(matrix.trace())},
        "feature_sample": sample,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=ROOT / ".local" / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result")
    run_experiment(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
