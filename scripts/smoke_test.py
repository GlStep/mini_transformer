"""Quick check before the long run. Run on the GPU box after scripts/setup.sh:

    uv run python scripts/smoke_test.py --config configs/rtx5090.yaml

1. memory: peak GPU memory for the worst-case batch (every sequence padded to max_len)
2. speed:  steps/s on real batches -> hours per epoch, epochs within max_hours
3. pipeline: train.py on a small data slice, push to a temporary "<repo>-smoke" hub repo, delete the local
   checkpoints, resume from the hub. The temporary repo is deleted afterwards.
"""
import argparse
import io
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import cast

import sentencepiece as spm
import torch
import torch.nn as nn
import yaml
from datasets import DatasetDict, load_from_disk

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from train import compute_loss, get_device, make_lr_lambda  # noqa: E402
from mini_transformer.config import Config, load_config  # noqa: E402
from mini_transformer.data.dataset import TranslationDataset, collate_fn  # noqa: E402
from mini_transformer.model.transformer import Transformer  # noqa: E402

SMOKE_DIR = ROOT / "checkpoints" / "smoke"
SUBSET_TRAIN_ROWS = 3000
SUBSET_VAL_ROWS = 200


def header(text: str) -> None:
    print(f"\n=== {text}")


def build(cfg: Config, vocab_size: int, pad_id: int, device: torch.device):
    model = Transformer(vocab_size=vocab_size, d_model=cfg.model.d_model, n_heads=cfg.model.n_heads, d_ff=cfg.model.d_ff,
                        n_layers=cfg.model.n_layers, dropout=cfg.model.dropout, pad_id=pad_id).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=make_lr_lambda(cfg.model.d_model, cfg.training.warmup_steps))
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=0.1)
    return model, optimizer, scheduler, loss_fn


def train_step(model, optimizer, scheduler, loss_fn, batch, device, cfg: Config) -> float:
    """Same as one step in train.py."""
    model.train()
    loss, _ = compute_loss(model, batch, loss_fn, device)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
    optimizer.step()
    scheduler.step()
    return loss.item()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def free(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def check_memory(cfg: Config, vocab_size: int, pad_id: int, device: torch.device) -> None:
    header(f"1. memory: worst-case batch ({cfg.training.batch_size} x {cfg.model.max_len} tokens)")
    model, optimizer, scheduler, loss_fn = build(cfg, vocab_size, pad_id, device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    bs, length = cfg.training.batch_size, cfg.model.max_len
    batch = {"src_ids": torch.randint(8, vocab_size, (bs, length)), "tgt_ids": torch.randint(8, vocab_size, (bs, length))}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        train_step(model, optimizer, scheduler, loss_fn, batch, device, cfg)
    sync(device)

    if device.type == "cuda":
        peak = torch.cuda.max_memory_reserved()
        total = torch.cuda.get_device_properties(0).total_memory
    elif device.type == "mps":
        peak = torch.mps.driver_allocated_memory()
        total = torch.mps.recommended_max_memory()
    else:
        print("(no memory stats on cpu)")
        return

    gib = 2 ** 30
    print(f"peak: {peak / gib:.1f} GiB of {total / gib:.1f} GiB ({peak / total:.0%})")
    if peak / total > 0.92:
        print("WARNING: very close to the limit, a long batch can run out of memory. Lower batch_size.")
    else:
        fits = int(bs * 0.9 * total / peak) // 16 * 16
        print(f"OK. Rough upper bound for batch_size at 90% memory: ~{fits}")

    del model, optimizer, scheduler, batch
    free(device)


def make_subset(cfg: Config) -> Path:
    """Small copy of the processed data, so loading takes seconds instead of minutes."""
    subset_dir = SMOKE_DIR / "data"
    for pair in cfg.data.pairs:
        if (subset_dir / pair).exists():
            continue
        ds = cast(DatasetDict, load_from_disk(ROOT / cfg.data.processed_dir / pair))
        DatasetDict({
            "train": ds["train"].select(range(min(SUBSET_TRAIN_ROWS, len(ds["train"])))),
            "validation": ds["validation"].select(range(min(SUBSET_VAL_ROWS, len(ds["validation"])))),
        }).save_to_disk(subset_dir / pair)
    return subset_dir


def check_speed(cfg: Config, subset_dir: Path, vocab_size: int, pad_id: int, device: torch.device, n_steps: int) -> None:
    header(f"2. speed: {n_steps} steps on real batches of {cfg.training.batch_size}")
    ds = TranslationDataset(cfg.data.pairs, subset_dir, ROOT / cfg.tokenizer.model_path, split="train", max_len=cfg.model.max_len)
    kept_fraction = len(ds) / (2 * SUBSET_TRAIN_ROWS * len(cfg.data.pairs))

    model, optimizer, scheduler, loss_fn = build(cfg, vocab_size, pad_id, device)
    rng = random.Random(0)

    def random_batch():
        return collate_fn([ds[i] for i in rng.sample(range(len(ds)), cfg.training.batch_size)], pad_id)

    for _ in range(5):  # warmup (cuda kernels, allocator)
        train_step(model, optimizer, scheduler, loss_fn, random_batch(), device, cfg)
    sync(device)

    batches = [random_batch() for _ in range(n_steps)]
    t0 = time.perf_counter()
    for batch in batches:
        train_step(model, optimizer, scheduler, loss_fn, batch, device, cfg)
    sync(device)
    seconds_per_step = (time.perf_counter() - t0) / n_steps

    n_pairs = sum(len(cast(DatasetDict, load_from_disk(ROOT / cfg.data.processed_dir / p))["train"]) for p in cfg.data.pairs)
    n_examples = 2 * n_pairs * kept_fraction
    steps_per_epoch = n_examples / cfg.training.batch_size
    hours_per_epoch = steps_per_epoch * seconds_per_step / 3600

    print(f"{1 / seconds_per_step:.2f} steps/s ({seconds_per_step * 1000:.0f} ms/step)")
    print(f"full data: ~{n_examples / 1e6:.2f}M examples -> ~{steps_per_epoch:,.0f} steps/epoch -> ~{hours_per_epoch:.2f} h/epoch")
    if cfg.training.max_hours:
        epochs = cfg.training.max_hours / hours_per_epoch
        print(f"max_hours {cfg.training.max_hours} -> ~{epochs:.1f} epochs, ~{epochs * steps_per_epoch:,.0f} steps "
              f"(warmup_steps {cfg.training.warmup_steps})")

    del model, optimizer, scheduler, batches
    free(device)


def run_train(config_path: Path, extra: list[str]) -> str:
    cmd = [sys.executable, str(ROOT / "train.py"), "--config", str(config_path), *extra]
    print("$", " ".join(cmd[1:]))
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    lines = [line for line in result.stdout.splitlines() if "it/s]" not in line and "s/it]" not in line]
    if result.returncode != 0:
        print("\n".join(lines[-20:]))
        print(result.stderr[-3000:])
        raise SystemExit(f"train.py failed with exit code {result.returncode}")
    for line in lines:
        if any(key in line for key in ("Hub", "Resumed", "Stopped", "Saved checkpoint", "Looking")):
            print("   ", line.strip())
    return result.stdout


def check_pipeline(cfg: Config, subset_dir: Path, use_hub: bool, device_args: list[str]) -> None:
    from huggingface_hub import HfApi

    smoke_repo = f"{cfg.hub.repo_id}-smoke" if use_hub and cfg.hub.repo_id else None
    header(f"3. pipeline: train.py, checkpoint, {'push to ' + smoke_repo + ', ' if smoke_repo else ''}resume")

    ckpt_dir = SMOKE_DIR / "ckpt"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    raw = asdict(cfg)
    raw["data"]["processed_dir"] = str(subset_dir)
    raw["training"].update({"checkpoint_dir": str(ckpt_dir), "save_every_steps": 10, "max_hours": None, "num_epochs": 1})
    raw["hub"] = {"repo_id": smoke_repo, "push_every_minutes": 0}
    config_path = SMOKE_DIR / "smoke_config.yaml"
    with open(config_path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)

    api = HfApi()
    try:
        run_train(config_path, ["--max-steps", "15", *device_args])
        if smoke_repo:
            shutil.rmtree(ckpt_dir)  # like a fresh instance: the only copy is on the hub now
        out = run_train(config_path, ["--resume", "latest", "--max-steps", "20", *device_args])
        if "Resumed from" not in out or "step 15" not in out:
            raise SystemExit("ERROR: the second run did not resume from step 15")
        print("resume OK" + (" (from the hub)" if smoke_repo else " (local)"))
    finally:
        if smoke_repo:
            api.delete_repo(smoke_repo, missing_ok=True)
            print(f"deleted temporary repo {smoke_repo}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rtx5090.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", type=int, default=30, help="timed steps for the speed estimate")
    parser.add_argument("--skip-hub", action="store_true", help="test checkpoint + resume locally only")
    args = parser.parse_args()
    cast(io.TextIOWrapper, sys.stdout).reconfigure(line_buffering=True)  # show progress immediately, also when piped into a log

    cfg = load_config(ROOT / args.config)
    device = torch.device(args.device) if args.device else get_device()
    sp = spm.SentencePieceProcessor(model_file=str(ROOT / cfg.tokenizer.model_path))
    vocab_size, pad_id = sp.get_piece_size(), sp.pad_id()

    header("0. environment")
    print(f"torch {torch.__version__}, device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"config {args.config}: d_model {cfg.model.d_model}, heads {cfg.model.n_heads}, d_ff {cfg.model.d_ff}, "
          f"layers {cfg.model.n_layers}, batch {cfg.training.batch_size}, vocab {vocab_size}")

    check_memory(cfg, vocab_size, pad_id, device)
    subset_dir = make_subset(cfg)
    check_speed(cfg, subset_dir, vocab_size, pad_id, device, args.steps)
    check_pipeline(cfg, subset_dir, use_hub=not args.skip_hub, device_args=["--device", args.device] if args.device else [])

    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    print("\nAll checks passed. Start the run with: bash scripts/launch.sh " + args.config)


if __name__ == "__main__":
    main()
