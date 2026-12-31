"""测试集评估（每个 commit 只评一次）。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from evim.config import load_config
from evim.data import build_datasets, build_loaders
from evim.models import build_model
from evim.train import evaluate_model, git_commit


def confusion_matrix(preds, labels, num_classes):
    """计算混淆矩阵。

    Args:
        preds: 预测类别数组。
        labels: 真实类别数组。
        num_classes: 类别数。

    Returns:
        (num_classes, num_classes) 的混淆矩阵。
    """
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (labels, preds), 1)
    return matrix


@torch.no_grad()
def predict(model, loader, device):
    """推理全部样本。

    Args:
        model: 模型。
        loader: DataLoader。
        device: 设备。

    Returns:
        (logits, labels) 两个 numpy 数组。
    """
    model.eval()
    logits_all, labels_all = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        logits_all.append(logits.float().cpu())
        labels_all.append(labels)
    return torch.cat(logits_all).numpy(), torch.cat(labels_all).numpy()


def main(argv=None):
    """命令行入口。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--frozen-commit", required=True)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    commit = git_commit()
    if commit != args.frozen_commit:
        raise SystemExit(
            f"frozen commit mismatch: expected {args.frozen_commit}, "
            f"got {commit}"
        )

    run_dir = Path(config["output_dir"]) / f"seed{config['seed']}"
    checkpoint_path = (
        Path(args.checkpoint) if args.checkpoint else run_dir / "best.pt"
    )
    if not checkpoint_path.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets_ = build_datasets(
        config["data_root"], config["split_file"], config["stats_file"]
    )
    _, val_loader, test_loader = build_loaders(
        datasets_, int(config["batch_size"]), int(config.get("num_workers", 0))
    )

    model_kwargs = {}
    if "stem_strides" in config:
        model_kwargs["stem_strides"] = tuple(config["stem_strides"])
    if "width" in config:
        model_kwargs["width"] = config["width"]
    model = build_model(
        config["model"], num_classes=int(config["num_classes"]), **model_kwargs
    )
    if config.get("ablate_hsm"):
        from evim.models.ablation import replace_hsm

        replace_hsm(model)
    model = model.to(device)
    state = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(state["model"])

    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    val_metrics = evaluate_model(model, val_loader, criterion, device)
    logits, labels = predict(model, test_loader, device)
    preds = logits.argmax(1)
    test_acc = float((preds == labels).mean())

    matrix = confusion_matrix(preds, labels, int(config["num_classes"]))
    per_class = matrix.diagonal() / np.maximum(matrix.sum(axis=1), 1)
    np.savez(run_dir / "predictions.npz", logits=logits, labels=labels)
    np.save(run_dir / "confusion.npy", matrix)
    metrics = {
        "commit": commit,
        "val_acc": round(val_metrics["acc"], 4),
        "test_acc": round(test_acc, 4),
        "per_class_acc": [round(float(v), 4) for v in per_class],
        "worst_classes": np.argsort(per_class)[:5].tolist(),
        "best_classes": np.argsort(per_class)[-5:].tolist(),
    }
    (run_dir / "test_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"test_acc={test_acc:.4f} val_acc={val_metrics['acc']:.4f}")


if __name__ == "__main__":
    main()
