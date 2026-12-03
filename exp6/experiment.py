import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import __version__ as torchvision_version
from torchvision.datasets import FashionMNIST
from torchvision.models import Inception_V3_Weights, inception_v3


ROOT = Path(__file__).resolve().parent
WEIGHTS = Inception_V3_Weights.IMAGENET1K_V1
LEARNING_RATES = {"pretrained": 1e-4, "scratch": 1e-3}
MODEL_LABELS = {"pretrained": "ImageNet fine-tuning", "scratch": "From scratch"}
INPUT_SIZE = 299
DATASET_MIRROR = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


def load_subsets(data_dir, subset_divisor, seed):
    dataset = FashionMNIST
    if DATASET_MIRROR not in dataset.mirrors:
        dataset.mirrors = [DATASET_MIRROR, *dataset.mirrors]
    rng = np.random.default_rng(seed)
    subsets = []
    for train in (True, False):
        split = dataset(data_dir, train=train, download=True)
        size = len(split) // subset_divisor
        if size < 1:
            raise ValueError("The subset divisor must leave at least one sample per split.")
        indices = rng.choice(len(split), size, replace=False)
        subsets.append(TensorDataset(split.data[indices], split.targets[indices]))
    return subsets


def build_model(variant, device):
    if variant == "pretrained":
        model = inception_v3(weights=WEIGHTS, transform_input=False)
        model.aux_logits = False
        model.AuxLogits = None
    else:
        model = inception_v3(weights=None, aux_logits=False, init_weights=True)
    model.fc = nn.Linear(model.fc.in_features, len(FashionMNIST.classes))
    return model.to(device, memory_format=torch.channels_last)


def model_structure(model, device):
    rows = []

    def record(name):
        def hook(module, inputs, output):
            rows.append((name, type(module).__name__, " × ".join(map(str, output.shape[1:]))))
        return hook

    hooks = [module.register_forward_hook(record(name)) for name, module in model.named_children()]
    try:
        model.eval()
        with torch.inference_mode():
            sample = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
            model(sample.contiguous(memory_format=torch.channels_last))
    finally:
        for hook in hooks:
            hook.remove()

    lines = [f"{'Layer':<20} {'Module':<16} Shape per image", f"{'Input':<20} {'':<16} 3 × 299 × 299"]
    lines.extend(f"{name:<20} {kind:<16} {shape}" for name, kind, shape in rows)
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    lines.append(f"Trainable parameters: {parameter_count:,}")
    return "\n".join(lines), parameter_count


def prepare_images(images, device):
    images = images.to(device, non_blocking=True).unsqueeze(1).float()
    images = F.interpolate(
        images, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False,
    )
    images.mul_(2 / 255).sub_(1)
    return images.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


def run_epoch(model, loader, device, use_amp, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.int64, device=device)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = prepare_images(images, device)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss.add_(loss.detach() * labels.numel())
            total_correct.add_(logits.detach().argmax(1).eq(labels).sum())

    size = len(loader.dataset)
    return total_loss.item() / size, total_correct.item()


def train_model(variant, subsets, device, use_amp, epochs, batch_size, seed, output_dir):
    torch.manual_seed(seed)
    train_set, test_set = subsets
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, pin_memory=device.type == "cuda")
    model = build_model(variant, device)
    structure, parameter_count = model_structure(model, device)
    (output_dir / "model_structure.txt").write_text(structure + "\n", encoding="utf-8")
    print(f"\n{MODEL_LABELS[variant]}\n{structure}")
    learning_rate = LEARNING_RATES[variant]
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, fused=device.type == "cuda")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_correct = run_epoch(model, train_loader, device, use_amp, optimizer)
        test_loss, test_correct = run_epoch(model, test_loader, device, use_amp)
        row = {
            "model": variant,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_correct": train_correct,
            "train_accuracy": train_correct / len(train_set),
            "test_loss": test_loss,
            "test_correct": test_correct,
            "test_accuracy": test_correct / len(test_set),
        }
        if not np.isfinite([train_loss, test_loss]).all():
            raise RuntimeError(f"Non-finite loss in {variant} at epoch {epoch}.")
        history.append(row)
        print(
            f"[{variant}] {epoch:02d}/{epochs:02d} "
            f"train loss {train_loss:.4f}, accuracy {row['train_accuracy']:.2%} | "
            f"test loss {test_loss:.4f}, accuracy {row['test_accuracy']:.2%}",
            flush=True,
        )
    return history, {
        "initial_weights": WEIGHTS.name if variant == "pretrained" else "random",
        "learning_rate": learning_rate,
        "trainable_parameters": parameter_count,
        "final": history[-1],
        "highest_test_accuracy": max(history, key=lambda row: row["test_accuracy"]),
        "lowest_test_loss": min(history, key=lambda row: row["test_loss"]),
    }


def plot_results(histories, output_path):
    fig = Figure(figsize=(9, 3.65), layout="constrained")
    axes = fig.subplots(1, 2)
    for variant, history in histories.items():
        epochs = [row["epoch"] for row in history]
        color, marker = ("#0d6f68", "o") if variant == "pretrained" else ("#ae5521", "s")
        for axis, field, scale in zip(axes, ("test_loss", "test_accuracy"), (1, 100)):
            axis.plot(
                epochs, [row[field] * scale for row in history],
                color=color, marker=marker, linewidth=1.8, markersize=4,
                label=MODEL_LABELS[variant],
            )
    for axis, title, label in zip(
        axes, ("Test cross-entropy", "Test accuracy"), ("Loss", "Accuracy (%)"),
    ):
        axis.set(title=title, xlabel="Epoch", ylabel=label, xticks=epochs)
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    if len(histories) > 1:
        axes[1].legend(loc="lower right", frameon=False)
    fig.savefig(output_path, dpi=160)


def run_experiment(
    model="both", epochs=10, batch_size=16, subset_divisor=10, seed=42,
    device="auto", fp32=False, data_dir=ROOT / ".local" / "data", output_dir=None,
):
    if model not in ("both", *LEARNING_RATES):
        raise ValueError(f"Unknown model variant: {model}")
    if epochs < 1 or batch_size < 1 or subset_divisor < 1:
        raise ValueError("Epochs, batch size, and subset divisor must be positive.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    use_amp = device.type == "cuda" and not fp32 and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.hub.set_dir(str(ROOT / ".local" / "torch" / "hub"))
    subsets = load_subsets(Path(data_dir), subset_divisor, seed)
    train_set, test_set = subsets
    print(
        f"{device} | {'BF16 autocast' if use_amp else 'FP32'} | "
        f"train: {len(train_set):,} | test: {len(test_set):,}",
        flush=True,
    )

    if output_dir is None:
        output_dir = ROOT / "result" if model == "both" else ROOT / ".local" / f"{model}-rerun"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    histories, models = {}, {}
    for variant in LEARNING_RATES if model == "both" else (model,):
        histories[variant], models[variant] = train_model(
            variant, subsets, device, use_amp, epochs, batch_size, seed, output_dir,
        )

    rows = [row for history in histories.values() for row in history]
    with (output_dir / "history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if "pretrained" in histories:
        plot_results({"pretrained": histories["pretrained"]}, output_dir / "pretrained.png")
    if "scratch" in histories:
        plot_results(histories, output_dir / ("comparison.png" if model == "both" else "scratch.png"))

    summary = {
        "dataset": "Fashion-MNIST",
        "train_samples": len(train_set),
        "test_samples": len(test_set),
        "subset_divisor": subset_divisor,
        "subset_seed": seed,
        "training_seed": seed,
        "input_shape": [3, INPUT_SIZE, INPUT_SIZE],
        "input_range": [-1, 1],
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "Adam",
        "auxiliary_classifier": False,
        "precision": "BF16 autocast" if use_amp else "FP32",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision_version,
        "models": models,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Compare Inception-v3 training on Fashion-MNIST.")
    parser.add_argument("--model", choices=("both", *LEARNING_RATES), default="both")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--subset-divisor", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--fp32", action="store_true", help="Disable CUDA BF16 autocast.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / ".local" / "data")
    parser.add_argument("--output-dir", type=Path)
    run_experiment(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
