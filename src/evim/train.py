"""训练入口与评估函数。"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn

from evim.config import load_config
from evim.data import build_datasets, build_loaders
from evim.models import build_model
from evim.utils import AverageMeter, get_logger, seed_everything


def git_commit():
    """返回当前 git commit。

    Returns:
        commit 哈希，失败返回 None。
    """
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def build_optimizer(model, config):
    """构建 AdamW 优化器。

    Args:
        model: 模型。
        config: 配置字典。

    Returns:
        torch.optim.AdamW。
    """
    return torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )


def build_scheduler(optimizer, epochs, warmup_epochs):
    """构建 warmup + cosine 调度器。

    Args:
        optimizer: 优化器。
        epochs: 总轮数。
        warmup_epochs: 预热轮数。

    Returns:
        LambdaLR 调度器。
    """

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model, loader, criterion, optimizer, scaler, device, amp_enabled
):
    """训练一个 epoch。

    Args:
        model: 模型。
        loader: 训练 DataLoader。
        criterion: 损失函数。
        optimizer: 优化器。
        scaler: GradScaler 或 None。
        device: 设备。
        amp_enabled: 是否启用 AMP。

    Returns:
        (平均损失, 准确率)。
    """
    model.train()
    loss_meter, correct, total = AverageMeter(), 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        loss_meter.update(loss.item(), images.size(0))
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_meter.avg, correct / max(1, total)


@torch.no_grad()
def evaluate_model(model, loader, criterion, device):
    """评估模型。

    Args:
        model: 模型。
        loader: 评估 DataLoader。
        criterion: 损失函数。
        device: 设备。

    Returns:
        字典：loss、acc。
    """
    model.eval()
    loss_meter, correct, total = AverageMeter(), 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss_meter.update(loss.item(), images.size(0))
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return {"loss": loss_meter.avg, "acc": correct / max(1, total)}


def run_training(config, output_dir=None):
    """执行完整训练流程。

    Args:
        config: 配置字典。
        output_dir: 输出目录覆盖。

    Returns:
        运行目录 Path。
    """
    seed = int(config["seed"])
    seed_everything(seed)
    if output_dir is not None:
        config["output_dir"] = str(output_dir)
    run_dir = Path(config["output_dir"]) / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("evim.train", run_dir / "train.log")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets_ = build_datasets(
        config["data_root"], config["split_file"], config["stats_file"]
    )
    train_loader, val_loader, _ = build_loaders(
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

        replaced = replace_hsm(model)
        logger.info("已替换 %d 个 HSM 模块为等容量卷积（消融）", replaced)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(
        optimizer, int(config["epochs"]), int(config["warmup_epochs"])
    )

    amp_enabled = bool(config.get("amp", False)) and device.type == "cuda"
    scaler = (
        torch.amp.GradScaler("cuda", enabled=amp_enabled)
        if amp_enabled
        else None
    )

    # 产物保存
    (run_dir / "config.yaml").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    history = []
    best_acc = 0.0
    epoch_times = []

    for epoch in range(int(config["epochs"])):
        start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            amp_enabled,
        )
        val = evaluate_model(model, val_loader, criterion, device)
        scheduler.step()
        epoch_time = time.perf_counter() - start
        epoch_times.append(epoch_time)
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val["loss"], 4),
            "val_acc": round(val["acc"], 4),
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_s": round(epoch_time, 1),
        }
        history.append(record)
        if val["acc"] > best_acc:
            best_acc = val["acc"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": best_acc,
                },
                run_dir / "best.pt",
            )
        logger.info(
            "epoch %d/%d train_loss=%.4f train_acc=%.4f "
            "val_loss=%.4f val_acc=%.4f %.1fs",
            epoch + 1,
            config["epochs"],
            train_loss,
            train_acc,
            val["loss"],
            val["acc"],
            epoch_time,
        )
        if device.type == "cuda":
            record["peak_mem_MiB"] = round(
                torch.cuda.max_memory_allocated() / 2**20, 1
            )

    torch.save({"model": model.state_dict()}, run_dir / "last.pt")
    summary = {
        "best_val_acc": round(best_acc, 4),
        "epochs": int(config["epochs"]),
        "total_s": round(sum(epoch_times), 1),
        "mean_epoch_s": round(sum(epoch_times) / len(epoch_times), 1),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps({"history": history, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    meta = {
        "commit": git_commit(),
        "command": " ".join(sys.argv),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "cpu",
        "seed": seed,
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("训练完成，best val acc=%.4f -> %s", best_acc, run_dir)
    return run_dir


def main(argv=None):
    """命令行入口。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.epochs is not None:
        config["epochs"] = args.epochs
    run_training(config, args.output_dir)


if __name__ == "__main__":
    main()
