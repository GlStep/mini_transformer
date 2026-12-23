from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    pairs: list[str]
    raw_dir: str
    processed_dir: str
    download_sample_size: int | None


@dataclass
class TokenizerConfig:
    model_path: str
    vocab_size: int
    input_sentence_size: int = 0  # 0 = use the whole corpus


@dataclass
class ModelConfig:
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    dropout: float
    max_len: int


@dataclass
class TrainingConfig:
    batch_size: int
    num_epochs: int
    grad_clip: float
    warmup_steps: int
    checkpoint_dir: str
    seed: int = 42
    save_every_steps: int = 2000
    keep_last_checkpoints: int = 3
    max_hours: float | None = None  # stop cleanly (validate, save, push final) after this much training time


@dataclass
class HubConfig:
    repo_id: str | None = None  # None = no hub sync
    push_every_minutes: float = 30


@dataclass
class Config:
    data: DataConfig
    tokenizer: TokenizerConfig
    model: ModelConfig
    training: TrainingConfig
    hub: HubConfig = field(default_factory=HubConfig)


def load_config(path: str | Path = "config.yaml") -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return config_from_dict(raw)


def config_from_dict(raw: dict) -> Config:
    """Also used to rebuild the config stored inside a checkpoint (saved with dataclasses.asdict)."""
    return Config(
        data=DataConfig(**raw["data"]),
        tokenizer=TokenizerConfig(**raw["tokenizer"]),
        model=ModelConfig(**raw["model"]),
        training=TrainingConfig(**raw["training"]),
        hub=HubConfig(**(raw.get("hub") or {})),
    )