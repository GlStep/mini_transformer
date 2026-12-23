import argparse
import signal
import time
from dataclasses import asdict
from pathlib import Path
from tqdm import tqdm

import sentencepiece as spm
import matplotlib.pyplot as plt
import torch
import yaml
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from mini_transformer.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from mini_transformer.data.dataset import TranslationDataset, collate_fn
from mini_transformer.hub import HubSync, download_latest
from mini_transformer.model.transformer import Transformer
from mini_transformer.config import Config, load_config


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def make_masks(model: Transformer, src: torch.Tensor, tgt_input: torch.Tensor):
    src_mask = model.make_padding_mask(src)
    tgt_padding_mask = model.make_padding_mask(tgt_input)
    causal_mask = model.make_causal_mask(tgt_input.size(1))

    tgt_self_mask = tgt_padding_mask | causal_mask
    cross_mask = src_mask

    return src_mask, tgt_self_mask, cross_mask

def make_lr_lambda(d_model: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        step = max(step, 1)
        return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))
    return lr_lambda


class StopRequest:
    def __init__(self):
        self.requested = False
        signal.signal(signal.SIGINT, self._handle)
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        print(f"\nReceived signal {signum}, saving checkpoint after the current step...")
        self.requested = True


def epoch_loader(train_ds, cfg: Config, pad_id: int, epoch: int, skip_batches: int) -> DataLoader:
    generator = torch.Generator().manual_seed(cfg.training.seed + epoch)
    indices = torch.randperm(len(train_ds), generator=generator).tolist()
    indices = indices[skip_batches * cfg.training.batch_size:]
    # own generator: otherwise creating the iterator draws from the global RNG and shifts the dropout masks after a resume
    return DataLoader(Subset(train_ds, indices), batch_size=cfg.training.batch_size, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id), generator=generator)


def compute_loss(model, batch, loss_fn, device):
    src = batch["src_ids"].to(device)
    tgt = batch["tgt_ids"].to(device)

    tgt_input = tgt[:, :-1]
    tgt_target = tgt[:, 1:]

    src_mask, tgt_self_mask, cross_mask = make_masks(model, src, tgt_input)
    logits = model(src, tgt_input, src_mask=src_mask, self_mask=tgt_self_mask, cross_mask=cross_mask)
    loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_target.reshape(-1))
    return loss, tgt_target


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, pad_id):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in tqdm(loader, desc="validation"):
        loss, tgt_target = compute_loss(model, batch, loss_fn, device)
        n_tokens = (tgt_target != pad_id).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
    return total_loss / total_tokens


def rng_state() -> dict:
    state = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state

def restore_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"].cpu())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", default=None, help="path to a checkpoint, 'latest' (newest local one, else latest.pt from the hub repo) or 'hub' (always from the hub)")
    parser.add_argument("--device", default=None, help="force a device (cpu, cuda, mps); default: best available")
    parser.add_argument("--max-steps", type=int, default=None, help="stop (and save) after this many total steps, for quick tests")
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint_dir = Path(cfg.training.checkpoint_dir)
    device = torch.device(args.device) if args.device else get_device()
    print(f"Using device: {device}")

    torch.manual_seed(cfg.training.seed)

    hub = HubSync(cfg.hub.repo_id, cfg.hub.push_every_minutes, checkpoint_dir / "hub_staging") if cfg.hub.repo_id else None

    sp = spm.SentencePieceProcessor(model_file=str(cfg.tokenizer.model_path))
    pad_id = sp.pad_id()
    vocab_size = sp.get_piece_size()

    train_ds = TranslationDataset(cfg.data.pairs, Path(cfg.data.processed_dir), Path(cfg.tokenizer.model_path), split="train", max_len=cfg.model.max_len)
    val_ds = TranslationDataset(cfg.data.pairs, Path(cfg.data.processed_dir), Path(cfg.tokenizer.model_path), split="validation", max_len=cfg.model.max_len)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id), generator=torch.Generator())

    model = Transformer(vocab_size=vocab_size, d_model=cfg.model.d_model, n_heads=cfg.model.n_heads, d_ff=cfg.model.d_ff, n_layers=cfg.model.n_layers, dropout=cfg.model.dropout, pad_id=pad_id).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=make_lr_lambda(cfg.model.d_model, cfg.training.warmup_steps))
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=0.1)

    global_step = 0
    start_epoch = 0
    batches_done = 0  # batches already trained in start_epoch
    all_train_losses: list[float] = []
    val_losses: list[float] = []
    train_seconds_before = 0.0  # training time of earlier runs, so max_hours counts across resumes

    if args.resume:
        if args.resume in ("latest", "hub"):
            resume_path = latest_checkpoint(checkpoint_dir) if args.resume == "latest" else None
            if resume_path is None and cfg.hub.repo_id:
                print(f"Looking for {cfg.hub.repo_id}/latest.pt on the hub...")
                resume_path = download_latest(cfg.hub.repo_id, checkpoint_dir)
        else:
            resume_path = Path(args.resume)
        if resume_path is None:
            print(f"No checkpoint found in {checkpoint_dir}, starting from scratch")
        else:
            state = load_checkpoint(resume_path, device)
            if state["vocab_size"] != vocab_size:
                raise ValueError(f"Checkpoint vocab size {state['vocab_size']} != tokenizer vocab size {vocab_size}")
            if state["config"]["model"] != asdict(cfg.model):
                raise ValueError(f"Checkpoint model config {state['config']['model']} != current {asdict(cfg.model)}")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            restore_rng_state(state["rng"])
            global_step = state["global_step"]
            start_epoch = state["epoch"]
            batches_done = state["batches_done"]
            all_train_losses = state["train_losses"]
            val_losses = state["val_losses"]
            train_seconds_before = state.get("train_seconds", 0.0)
            print(f"Resumed from {resume_path}: step {global_step}, epoch {start_epoch + 1}, batch {batches_done}")

    t_start = time.monotonic()

    def train_seconds() -> float:
        return train_seconds_before + time.monotonic() - t_start

    def save(epoch: int, batches_done_in_epoch: int, force_push: bool = False) -> None:
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": rng_state(),
            "global_step": global_step,
            "epoch": epoch,
            "batches_done": batches_done_in_epoch,
            "train_losses": all_train_losses,
            "val_losses": val_losses,
            "train_seconds": train_seconds(),
            "config": asdict(cfg),
            "vocab_size": vocab_size,
            "pad_id": pad_id,
        }
        path = save_checkpoint(state, checkpoint_dir, global_step, cfg.training.keep_last_checkpoints)
        print(f"Saved checkpoint: {path}")
        if hub is not None:
            recent = all_train_losses[-200:]
            summary = [f"loss {sum(recent) / max(len(recent), 1):.3f}"]
            if val_losses:
                summary.append(f"val {val_losses[-1]:.3f}")
            summary += [f"{train_seconds() / 3600:.1f}h", f"epoch {epoch + 1 if batches_done_in_epoch else epoch}"]
            hub.maybe_push(path, global_step, force=force_push, summary=" · ".join(summary))

    stop = StopRequest()
    finished = True
    time_up = False
    max_seconds = cfg.training.max_hours * 3600 if cfg.training.max_hours else None
    if max_seconds:
        print(f"Time budget: {cfg.training.max_hours} h ({train_seconds_before / 3600:.2f} h already used)")

    for epoch in range(start_epoch, cfg.training.num_epochs):
        skip = batches_done if epoch == start_epoch else 0
        train_loader = epoch_loader(train_ds, cfg, pad_id, epoch, skip)
        model.train()

        epoch_loss = 0.0
        epoch_tokens = 0
        batch_idx = skip
        for batch in tqdm(train_loader, desc=f"train epoch {epoch + 1}", initial=skip, total=skip + len(train_loader)):
            loss, tgt_target = compute_loss(model, batch, loss_fn, device)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            optimizer.step()
            scheduler.step()

            global_step += 1
            batch_idx += 1

            n_tokens = (tgt_target != pad_id).sum().item()
            epoch_loss += loss.item() * n_tokens
            epoch_tokens += n_tokens
            all_train_losses.append(loss.item())

            hit_max_steps = args.max_steps is not None and global_step >= args.max_steps
            if stop.requested or hit_max_steps:
                save(epoch, batch_idx, force_push=True)
                finished = False
                break
            if max_seconds and train_seconds() >= max_seconds:
                print(f"\nTime budget of {cfg.training.max_hours} h reached at step {global_step}")
                time_up = True
                break
            if global_step % cfg.training.save_every_steps == 0:
                save(epoch, batch_idx)

        if not finished:
            break

        val_loss = evaluate(model, val_loader, loss_fn, device, pad_id)
        val_losses.append(val_loss)
        print(f"Epoch {epoch + 1}/{cfg.training.num_epochs} - Train Loss: {epoch_loss / max(epoch_tokens, 1):.4f} - Val Loss: {val_loss:.4f}")

        if time_up:
            # mid-epoch: resuming later continues in this epoch
            save(epoch, batch_idx, force_push=True)
            break
        save(epoch + 1, 0, force_push=True)

    if finished:
        torch.save({"model": model.state_dict(), "config": asdict(cfg), "vocab_size": vocab_size, "pad_id": pad_id, "global_step": global_step},
                   checkpoint_dir / "model_final.pt")
        print(f"Training finished, final weights: {checkpoint_dir / 'model_final.pt'}")
    else:
        print(f"Stopped at step {global_step}. Continue with: uv run python train.py --config {args.config} --resume latest")

    plt.plot(all_train_losses)
    plt.title("Training Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.savefig(checkpoint_dir / "training_loss.png")
    print(f"Saved training loss plot: {checkpoint_dir / 'training_loss.png'}")

    if hub is not None:
        hub.wait()
        if finished:
            with open(checkpoint_dir / "config_used.yaml", "w") as f:
                yaml.safe_dump(asdict(cfg), f, sort_keys=False)
            hub.push_final({
                "final/model_final.pt": checkpoint_dir / "model_final.pt",
                "final/training_loss.png": checkpoint_dir / "training_loss.png",
                "final/config.yaml": checkpoint_dir / "config_used.yaml",
            })

if __name__ == "__main__":
    main()
