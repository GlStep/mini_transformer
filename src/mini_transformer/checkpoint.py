import os
import re
from pathlib import Path
from typing import Any

import torch

CKPT_PATTERN = re.compile(r"ckpt_step_(\d+)\.pt$")


def save_checkpoint(state: dict[str, Any], checkpoint_dir: Path, step: int, keep_last: int) -> Path:
    """Save a full training state. Written to a temp file first, so a crash never leaves a broken checkpoint."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"ckpt_step_{step:08d}.pt"
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)
    prune_checkpoints(checkpoint_dir, keep_last)
    return path


def list_checkpoints(checkpoint_dir: Path) -> list[Path]:
    """All step checkpoints, oldest first."""
    if not checkpoint_dir.exists():
        return []
    found = [p for p in checkpoint_dir.iterdir() if CKPT_PATTERN.search(p.name)]
    return sorted(found, key=lambda p: int(CKPT_PATTERN.search(p.name).group(1)))  # type: ignore[union-attr]


def latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    checkpoints = list_checkpoints(checkpoint_dir)
    return checkpoints[-1] if checkpoints else None


def prune_checkpoints(checkpoint_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    for old in list_checkpoints(checkpoint_dir)[:-keep_last]:
        old.unlink()


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device)
