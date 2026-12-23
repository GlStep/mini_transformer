"""Sanity-check the trained SentencePiece tokenizer on the validation data.

uv run python scripts/check_tokenizer.py [--compare path/to/other.model]
"""
import argparse
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, cast

import sentencepiece as spm
from datasets import DatasetDict, load_from_disk

from mini_transformer.config import load_config

ROOT = Path(__file__).parent.parent
cfg = load_config(ROOT / "config.yaml")

SPECIAL_TOKENS = ["<2en>", "<2de>", "<2ru>", "<2zh>"]


def is_byte_piece(piece: str) -> bool:
    return len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">")


def script_of(piece: str) -> str:
    if is_byte_piece(piece):
        return "byte"
    piece = piece.replace("▁", "")
    if not piece:
        return "boundary"
    counts = Counter()
    for ch in piece:
        if "CJK" in unicodedata.name(ch, ""):
            counts["cjk"] += 1
        elif "CYRILLIC" in unicodedata.name(ch, ""):
            counts["cyrillic"] += 1
        elif "LATIN" in unicodedata.name(ch, ""):
            counts["latin"] += 1
        elif ch.isdigit():
            counts["digit"] += 1
        else:
            counts["other"] += 1
    return counts.most_common(1)[0][0]


def check_specials(sp: spm.SentencePieceProcessor) -> None:
    print(f"vocab size: {sp.get_piece_size()} (config: {cfg.tokenizer.vocab_size})")
    print(f"pad={sp.pad_id()} unk={sp.unk_id()} bos={sp.bos_id()} eos={sp.eos_id()}")
    for tok in SPECIAL_TOKENS:
        tid = sp.piece_to_id(tok)
        ok = tid != sp.unk_id() and sp.id_to_piece(tid) == tok and tid in sp.encode(tok, out_type=int)
        print(f"  {tok} -> id {tid} {'OK' if ok else 'PROBLEM (not a single piece)'}")

    scripts = Counter(script_of(sp.id_to_piece(i)) for i in range(sp.get_piece_size()))
    print("pieces per script:", dict(scripts.most_common()))


def sentences_by_lang() -> dict[str, list[str]]:
    by_lang: dict[str, list[str]] = {}
    for pair in cfg.data.pairs:
        lang_a, lang_b = pair.split("-")
        ds = cast(DatasetDict, load_from_disk(ROOT / cfg.data.processed_dir / pair))["validation"]
        for example in ds:
            t = cast(dict[str, Any], example)["translation"]
            by_lang.setdefault(f"{lang_a} ({pair})", []).append(t[lang_a])
            by_lang.setdefault(f"{lang_b} ({pair})", []).append(t[lang_b])
    return by_lang


def stats(sp: spm.SentencePieceProcessor, sentences: list[str], lang: str) -> dict[str, float]:
    encoded = sp.encode(sentences, out_type=int)
    n_tokens = sum(len(e) for e in encoded)
    n_unk = sum(e.count(sp.unk_id()) for e in encoded)
    byte_ids = {i for i in range(sp.get_piece_size()) if is_byte_piece(sp.id_to_piece(i))}
    n_byte = sum(1 for e in encoded for t in e if t in byte_ids)
    # chinese has no spaces, so measure per character there
    if lang.startswith("zh"):
        n_units = sum(len(s.replace(" ", "")) for s in sentences)
    else:
        n_units = sum(len(s.split()) for s in sentences)
    too_long = sum(len(e) + 2 > cfg.model.max_len for e in encoded)
    roundtrip = sum(sp.decode(e) == s for e, s in zip(encoded, sentences))
    return {
        "tok/sent": n_tokens / len(sentences),
        "tok/unit": n_tokens / n_units,
        "unk%": 100 * n_unk / n_tokens,
        "byte%": 100 * n_byte / n_tokens,  # only non-zero with byte_fallback
        f">{cfg.model.max_len}%": 100 * too_long / len(sentences),
        "roundtrip%": 100 * roundtrip / len(sentences),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / cfg.tokenizer.model_path))
    parser.add_argument("--compare", default=None, help="another .model file to compare against")
    args = parser.parse_args()

    models = {"new": spm.SentencePieceProcessor(model_file=args.model)}
    if args.compare:
        models["compare"] = spm.SentencePieceProcessor(model_file=args.compare)

    for name, sp in models.items():
        print(f"\n=== {name}: {args.model if name == 'new' else args.compare}")
        check_specials(sp)

    by_lang = sentences_by_lang()
    print("\nvalidation stats (tok/unit = tokens per word, per character for zh)")
    for lang, sentences in by_lang.items():
        for name, sp in models.items():
            s = stats(sp, sentences, lang)
            row = "  ".join(f"{k}={v:6.2f}" for k, v in s.items())
            print(f"{lang:14s} {name:8s} {row}")

    sp = models["new"]
    print("\nexamples:")
    for lang, sentences in by_lang.items():
        if "(en-" in lang and lang.startswith("en") and "de-en" not in lang:
            continue  # english shown once is enough
        print(f"  [{lang}] {sp.encode(sentences[0], out_type=str)}")


if __name__ == "__main__":
    main()
