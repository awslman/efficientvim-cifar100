"""训练入口：配置化训练、完整断点保存/恢复与验证集模型选择。"""

import argparse
import json
import math
import os
import platform
import random
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from evim.config import load_config, validate_config
from evim.data import build_datasets, build_loaders
from evim.models import build_model_from_config
from evim.utils import AverageMeter, get_logger, seed_everything


def git_commit() -> str | None:
    """Return current git HEAD commit SHA, or None if unavailable."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def build_optimizer(
    model: nn.Module, config: dict[str, Any]
) -> torch.optim.Optimizer:
    """Build AdamW optimizer from validated config."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build linear-warmup + cosine-annealing LambdaLR scheduler."""

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[float, float]:
    """Train one epoch and return ``(avg_loss, top1_accuracy)``.

    Only train loader batches are iterated; test data is never touched here.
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
def evaluate_model(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate model on a loader (used for val metrics and final metrics)."""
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


def _atomic_torch_save(state: dict[str, Any], path: Path) -> None:
    """Write checkpoint atomically via a temporary sibling file."""
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def _rng_states() -> dict[str, Any]:
    """Capture Python, NumPy and Torch (plus CUDA) RNG states."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: dict[str, Any]) -> None:
    """Restore RNG states captured by ``_rng_states``."""
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"].cpu())
    if torch.cuda.is_available() and states.get("cuda") is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in states["cuda"]])


def _resolve_resume_path(
    resume: str | Path | bool | None, run_dir: Path
) -> Path | None:
    if resume is None or resume is False:
        return None
    if isinstance(resume, str | Path) and str(resume) not in ("", "."):
        return Path(resume)
    return run_dir / "last.pt"


def _write_metrics(
    run_dir: Path,
    history: list[dict[str, Any]],
    epoch_times: list[float],
    best_acc: float,
) -> None:
    """Persist partial/full history and summary to ``metrics.json``."""
    total_s = sum(epoch_times)
    summary = {
        "best_val_acc": round(best_acc, 4),
        "epochs": len(history),
        "total_s": round(total_s, 1),
        "mean_epoch_s": round(total_s / max(1, len(epoch_times)), 1),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps({"history": history, "summary": summary}, indent=2),
        encoding="utf-8",
    )


@dataclass
class _TrainContext:
    """Mutable state bundle shared by training-loop helpers."""

    cfg: dict[str, Any]
    run_dir: Path
    logger: Any
    device: torch.device
    model: nn.Module
    train_loader: Any
    val_loader: Any
    criterion: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    scaler: Any
    amp_enabled: bool
    history: list[dict[str, Any]] = field(default_factory=list)
    epoch_times: list[float] = field(default_factory=list)
    best_acc: float = 0.0
    start_epoch: int = 0


def _build_context(
    config: dict[str, Any],
    output_dir: str | Path | None,
    resume: str | Path | bool | None,
) -> _TrainContext:
    """Validate config, seed RNG, build components and dump YAML."""
    overrides = (
        {"output_dir": str(output_dir)} if output_dir is not None else None
    )
    cfg = validate_config(config, overrides)
    if resume is not None:
        cfg["resume"] = str(resume) if isinstance(resume, Path) else resume

    seed_everything(int(cfg["seed"]))
    run_dir = Path(cfg["output_dir"]) / f"seed{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("evim.train", run_dir / "train.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datasets_ = build_datasets(
        cfg["data_root"], cfg["split_file"], cfg["stats_file"]
    )
    train_loader, val_loader, _ = build_loaders(
        datasets_, int(cfg["batch_size"]), int(cfg["num_workers"])
    )
    model = build_model_from_config(cfg).to(device)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(cfg["label_smoothing"])
    )
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(
        optimizer, int(cfg["epochs"]), int(cfg["warmup_epochs"])
    )
    amp_enabled = bool(cfg["amp"]) and device.type == "cuda"
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True) if amp_enabled else None
    )
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=True)
    return _TrainContext(
        cfg=cfg,
        run_dir=run_dir,
        logger=logger,
        device=device,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        amp_enabled=amp_enabled,
    )


def _apply_resume(ctx: _TrainContext) -> None:
    """Restore full training state and RNG from ``last.pt`` if requested."""
    resume_path = _resolve_resume_path(ctx.cfg.get("resume"), ctx.run_dir)
    if resume_path is None:
        return
    if not resume_path.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
    # last.pt 为本地自产可信文件，包含 numpy RNG 状态对象
    state = torch.load(
        resume_path, map_location=ctx.device, weights_only=False
    )
    ctx.model.load_state_dict(state["model"])
    ctx.optimizer.load_state_dict(state["optimizer"])
    ctx.scheduler.load_state_dict(state["scheduler"])
    if ctx.scaler is not None and state.get("scaler") is not None:
        ctx.scaler.load_state_dict(state["scaler"])
    ctx.best_acc = float(state["best_acc"])
    ctx.history = list(state["history"])
    ctx.epoch_times = list(state["epoch_times"])
    ctx.start_epoch = int(state["epoch"]) + 1
    _restore_rng_states(state["rng_states"])
    if ctx.start_epoch >= int(ctx.cfg["epochs"]):
        raise ValueError(
            f"checkpoint finished {ctx.start_epoch} epochs >= "
            f"epochs={ctx.cfg['epochs']}"
        )
    ctx.logger.info(
        "从 %s 恢复训练，起始 epoch=%d", resume_path, ctx.start_epoch
    )


def _run_one_epoch(ctx: _TrainContext, epoch: int) -> None:
    """Run one train+val epoch, update best checkpoint and persist progress."""
    if ctx.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    train_loss, train_acc = train_one_epoch(
        ctx.model,
        ctx.train_loader,
        ctx.criterion,
        ctx.optimizer,
        ctx.scaler,
        ctx.device,
        ctx.amp_enabled,
    )
    val = evaluate_model(ctx.model, ctx.val_loader, ctx.criterion, ctx.device)
    ctx.scheduler.step()
    epoch_time = time.perf_counter() - start
    ctx.epoch_times.append(epoch_time)

    record = _make_record(ctx, epoch, train_loss, train_acc, val, epoch_time)
    if ctx.device.type == "cuda":
        record["peak_mem_MiB"] = round(
            torch.cuda.max_memory_allocated() / 2**20, 1
        )
    ctx.history.append(record)
    if val["acc"] > ctx.best_acc:
        ctx.best_acc = val["acc"]
        _atomic_torch_save(
            {
                "model": ctx.model.state_dict(),
                "epoch": epoch,
                "val_acc": ctx.best_acc,
                "config": ctx.cfg,
            },
            ctx.run_dir / "best.pt",
        )
    _save_last_and_metrics(ctx, epoch)
    ctx.logger.info(
        "epoch %d/%d train_loss=%.4f train_acc=%.4f "
        "val_loss=%.4f val_acc=%.4f %.1fs",
        epoch + 1,
        ctx.cfg["epochs"],
        train_loss,
        train_acc,
        val["loss"],
        val["acc"],
        epoch_time,
    )


def _make_record(
    ctx: _TrainContext,
    epoch: int,
    train_loss: float,
    train_acc: float,
    val: dict[str, float],
    epoch_time: float,
) -> dict[str, Any]:
    """Build per-epoch history record dictionary."""
    record: dict[str, Any] = {
        "epoch": epoch,
        "train_loss": round(train_loss, 4),
        "train_acc": round(train_acc, 4),
        "val_loss": round(val["loss"], 4),
        "val_acc": round(val["acc"], 4),
        "lr": ctx.optimizer.param_groups[0]["lr"],
        "epoch_s": round(epoch_time, 1),
    }
    return record


def _save_last_and_metrics(ctx: _TrainContext, epoch: int) -> None:
    """Persist full ``last.pt`` resume state and current ``metrics.json``."""
    _atomic_torch_save(
        {
            "model": ctx.model.state_dict(),
            "optimizer": ctx.optimizer.state_dict(),
            "scheduler": ctx.scheduler.state_dict(),
            "scaler": (
                ctx.scaler.state_dict() if ctx.scaler is not None else None
            ),
            "epoch": epoch,
            "best_acc": ctx.best_acc,
            "history": ctx.history,
            "epoch_times": ctx.epoch_times,
            "rng_states": _rng_states(),
        },
        ctx.run_dir / "last.pt",
    )
    _write_metrics(ctx.run_dir, ctx.history, ctx.epoch_times, ctx.best_acc)


def _write_run_meta(
    ctx: _TrainContext, config_file: str | Path | None
) -> None:
    """Write ``run_meta.json`` with traceable command and environment info."""
    cfg = ctx.cfg
    seed = int(cfg["seed"])
    cmd = (
        f"python -m evim.cli train --config {config_file} --seed {seed}"
        if config_file
        else f"run_training(model={cfg['model']!r}, seed={seed})"
    )
    meta = {
        "commit": git_commit(),
        "command": cmd,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "amp": ctx.amp_enabled,
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "cpu"
        ),
        "seed": seed,
    }
    (ctx.run_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_training(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    resume: str | Path | bool | None = None,
    config_file: str | Path | None = None,
) -> Path:
    """Run training loop, selecting ``best.pt`` by best validation Top-1.

    Args:
        config: Configuration dict (validated internally).
        output_dir: Optional output root override (experiment group dir).
        resume: ``True`` resumes ``run_dir/last.pt``, or pass a ``last.pt``
            path; restores model, optimizer, scheduler, scaler, history
            and RNG states.
        config_file: Original YAML path recorded in ``run_meta.json``.

    Returns:
        Run directory ``output_dir/seed{seed}``.
    """
    ctx = _build_context(config, output_dir, resume)
    _apply_resume(ctx)
    epochs = int(ctx.cfg["epochs"])
    for epoch in range(ctx.start_epoch, epochs):
        _run_one_epoch(ctx, epoch)
    _write_run_meta(ctx, config_file)
    ctx.logger.info(
        "训练完成，best val acc=%.4f -> %s", ctx.best_acc, ctx.run_dir
    )
    return ctx.run_dir


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for training.

    Args:
        argv: Optional argument list overriding ``sys.argv``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        default=None,
        help="resume from last.pt (no value) or given checkpoint path",
    )
    args = parser.parse_args(argv)
    overrides = {
        "seed": args.seed,
        "epochs": args.epochs,
        "output_dir": args.output_dir,
    }
    config = load_config(args.config, overrides)
    run_training(config, resume=args.resume, config_file=args.config)


if __name__ == "__main__":
    main()
