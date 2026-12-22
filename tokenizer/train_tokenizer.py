from pathlib import Path
from typing import Any, cast

import sentencepiece as spm
from datasets import DatasetDict, load_from_disk

from mini_transformer.config import load_config

ROOT = Path(__file__).parent.parent
cfg = load_config(ROOT / "config.yaml")

PROCESSED_DIR = ROOT / cfg.data.processed_dir
TOKENIZER_DIR = Path(__file__).parent / "trained"
CORPUS_PATH = TOKENIZER_DIR / "corpus.txt"  # not tracked in git, rebuilt from the data

SPECIAL_TOKENS = ["<2en>", "<2de>", "<2ru>", "<2zh>"]


def build_corpus():
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)

    n_lines = 0
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        for pair in cfg.data.pairs:
            lang_a, lang_b = pair.split("-")
            ds = cast(DatasetDict, load_from_disk(PROCESSED_DIR / pair))
            train = ds["train"]
            for example in train:
                example = cast(dict[str, Any], example)
                translation = example["translation"]
                f.write(translation[lang_a] + "\n")
                f.write(translation[lang_b] + "\n")
                n_lines += 2
    print(f"Wrote {n_lines} lines to {CORPUS_PATH}")

def train_tokenizer() -> None:
    spm.SentencePieceTrainer.train(
        input=str(CORPUS_PATH),
        model_prefix=str(TOKENIZER_DIR / "spm"),
        vocab_size=cfg.tokenizer.vocab_size,
        model_type="bpe",
        character_coverage=0.9999,
        # randomly sample this many sentences instead of loading the whole corpus into RAM
        input_sentence_size=cfg.tokenizer.input_sentence_size,
        shuffle_input_sentence=True,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=SPECIAL_TOKENS,
    )

if __name__ == "__main__":
    build_corpus()
    train_tokenizer()
    print(f"Tokenizer trained and saved to {TOKENIZER_DIR}")
