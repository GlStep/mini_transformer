from pathlib import Path
from datasets import DatasetDict, load_dataset

from mini_transformer.config import load_config

ROOT = Path(__file__).parent.parent
DATASET_STRING = "Helsinki-NLP/opus-100"

def download(pairs: list[str], raw_dir: Path, sample_size: int | None = None):
    for pair in pairs:
        train_split = f"train[:{sample_size}]" if sample_size else "train"
        ds = DatasetDict({
            "train": load_dataset(DATASET_STRING, pair, split=train_split),
            "validation": load_dataset(DATASET_STRING, pair, split="validation"),
            "test": load_dataset(DATASET_STRING, pair, split="test"),
        })
        output_dir = raw_dir / pair
        output_dir.mkdir(parents=True, exist_ok=True)
        ds.save_to_disk(output_dir)
        print(f"Downloaded {pair} dataset ({len(ds['train'])} train examples) to {output_dir}")

if __name__ == "__main__":
    cfg = load_config(ROOT / "config.yaml")
    download(cfg.data.pairs, ROOT / cfg.data.raw_dir, sample_size=cfg.data.download_sample_size)
