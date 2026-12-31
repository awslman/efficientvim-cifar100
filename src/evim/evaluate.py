"""冻结后测试集评估：每个 checkpoint 默认只评一次并做完整性记录。"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from evim.config import load_config, validate_config
from evim.data import build_datasets, build_loaders
from evim.models import build_model_from_config
from evim.train import evaluate_model, git_commit


def confusion_matrix(
    preds: np.ndarray, labels: np.ndarray, num_classes: int
) -> np.ndarray:
    """Compute a (num_classes, num_classes) integer confusion matrix."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (labels, preds), 1)
    return matrix


@torch.no_grad()
def predict(
    model: nn.Module, loader: Any, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and return ``(logits, labels)`` numpy arrays."""
    model.eval()
    logits_all, labels_all = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        logits_all.append(logits.float().cpu())
        labels_all.append(labels)
    return torch.cat(logits_all).numpy(), torch.cat(labels_all).numpy()


def _tracked_files_dirty() -> bool:
    """Return True if tracked files have uncommitted modifications."""
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(result.stdout.strip())


def _file_sha256_prefix(path: Path, num_hex: int = 16) -> str:
    """Compute SHA256 hex digest prefix of a file without loading all bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:num_hex]


def run_evaluation(
    config: dict[str, Any],
    frozen_commit: str,
    checkpoint: str | Path | None = None,
    allow_dirty: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Evaluate ``best.pt`` once on the official test set after freezing.

    Args:
        config: Configuration dict (validated internally).
        frozen_commit: Expected git HEAD commit SHA (or unambiguous prefix).
        checkpoint: Optional checkpoint override (defaults to ``best.pt``).
        allow_dirty: Permit uncommitted tracked-file changes and record a
            warning in ``test_metrics.json`` instead of aborting.
        overwrite: Permit overwriting existing ``test_metrics.json``.

    Returns:
        Evaluation metrics dictionary written to ``test_metrics.json``.

    Raises:
        SystemExit: On commit mismatch, dirty worktree without ``allow_dirty``,
            existing ``test_metrics.json`` without ``overwrite``, or missing
            checkpoint.
    """
    cfg = validate_config(config)
    commit = git_commit()
    if not commit or (
        commit != frozen_commit and not commit.startswith(frozen_commit)
    ):
        raise SystemExit(
            f"frozen commit mismatch: expected {frozen_commit}, got {commit}"
        )

    dirty = _tracked_files_dirty()
    if dirty and not allow_dirty:
        raise SystemExit(
            "tracked working tree is dirty (uncommitted changes); commit or "
            "stash them first, or pass --allow-dirty to record a warning"
        )

    run_dir = Path(cfg["output_dir"]) / f"seed{cfg['seed']}"
    metrics_path = run_dir / "test_metrics.json"
    if metrics_path.exists() and not overwrite:
        raise SystemExit(
            f"{metrics_path} already exists; test set is evaluated once per "
            "checkpoint. Pass --overwrite only to intentionally re-evaluate."
        )

    checkpoint_path = Path(checkpoint) if checkpoint else run_dir / "best.pt"
    if not checkpoint_path.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets_ = build_datasets(
        cfg["data_root"], cfg["split_file"], cfg["stats_file"]
    )
    _, val_loader, test_loader = build_loaders(
        datasets_, int(cfg["batch_size"]), int(cfg["num_workers"])
    )

    model = build_model_from_config(cfg).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])

    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(cfg["label_smoothing"])
    )
    val_metrics = evaluate_model(model, val_loader, criterion, device)
    logits, labels = predict(model, test_loader, device)
    preds = logits.argmax(1)
    test_acc = float((preds == labels).mean())

    matrix = confusion_matrix(preds, labels, int(cfg["num_classes"]))
    per_class = matrix.diagonal() / np.maximum(matrix.sum(axis=1), 1)
    np.savez(run_dir / "predictions.npz", logits=logits, labels=labels)
    np.save(run_dir / "confusion.npy", matrix)

    run_meta_path = run_dir / "run_meta.json"
    train_commit = None
    if run_meta_path.exists():
        train_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
        train_commit = train_meta.get("commit")

    metrics = {
        "commit": commit,
        "train_commit": train_commit,
        "checkpoint_sha256": _file_sha256_prefix(checkpoint_path),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dirty_worktree": bool(dirty),
        "dirty_warning": (
            "evaluated with uncommitted tracked-file changes"
            if dirty
            else None
        ),
        "val_acc": round(val_metrics["acc"], 4),
        "test_acc": round(test_acc, 4),
        "per_class_acc": [round(float(v), 4) for v in per_class],
        "worst_classes": np.argsort(per_class)[:5].tolist(),
        "best_classes": np.argsort(per_class)[-5:].tolist(),
    }
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"test_acc={test_acc:.4f} val_acc={val_metrics['acc']:.4f}")
    return metrics


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for frozen test evaluation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--frozen-commit", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    overrides = {"seed": args.seed}
    config = load_config(args.config, overrides)
    run_evaluation(
        config,
        frozen_commit=args.frozen_commit,
        checkpoint=args.checkpoint,
        allow_dirty=args.allow_dirty,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
