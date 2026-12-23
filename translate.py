import argparse

import torch
import sentencepiece as spm

from mini_transformer.checkpoint import latest_checkpoint
from mini_transformer.model.transformer import Transformer
from mini_transformer.config import Config, config_from_dict, load_config
from pathlib import Path


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def find_checkpoint(checkpoint_dir: Path) -> Path:
    final = checkpoint_dir / "model_final.pt"
    if final.exists():
        return final
    latest = latest_checkpoint(checkpoint_dir)
    if latest is None:
        raise FileNotFoundError(f"No checkpoint in {checkpoint_dir}")
    return latest

def load_model(checkpoint_path: Path, vocab_size: int, device: torch.device) -> tuple[Transformer, Config]:
    state = torch.load(checkpoint_path, map_location=device)
    cfg = config_from_dict(state["config"])
    if state["vocab_size"] != vocab_size:
        raise ValueError(f"Checkpoint vocab size {state['vocab_size']} != tokenizer vocab size {vocab_size}")

    model = Transformer(
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        d_ff=cfg.model.d_ff,
        n_layers=cfg.model.n_layers,
        pad_id=state["pad_id"],
        vocab_size=vocab_size,
    )
    model.load_state_dict(state["model"])
    model.to(device)
    model.eval()
    print(f"Loaded {checkpoint_path} (step {state.get('global_step', '?')})")

    return model, cfg

@torch.no_grad()
def greedy_decode(model: Transformer, sp: spm.SentencePieceProcessor, src_sentence: str, tgt_lang: str, device: torch.device, max_len: int) -> str:
    tag_id = sp.piece_to_id(f"<2{tgt_lang}>")
    src_ids = [tag_id] + sp.encode(src_sentence, out_type=int)
    src = torch.tensor([src_ids], device=device)

    src_mask = model.make_padding_mask(src)
    encoder_output = model.encode(src, src_mask=src_mask)

    tgt_ids = [sp.bos_id()]

    for _ in range(max_len):
        tgt = torch.tensor([tgt_ids], device=device)
        tgt_self_mask = model.make_causal_mask(tgt.size(1))

        decoder_output = model.decode(tgt, encoder_output, self_mask=tgt_self_mask, cross_mask=src_mask)
        logits = model.output_proj(decoder_output)

        next_token_logits = logits[:, -1, :]
        next_token_id = torch.argmax(next_token_logits, dim=-1).item()

        tgt_ids.append(int(next_token_id))

        if next_token_id == sp.eos_id():
            break

    return sp.decode(tgt_ids[1:], out_type=str)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", type=str, help="Text to translate")
    parser.add_argument("--lang", type=str, default="en", help="Target language (e.g.: en, de, ru, zh)")
    parser.add_argument("--config", default="config.yaml", help="used for the tokenizer and checkpoint paths")
    parser.add_argument("--checkpoint", default=None, help="default: model_final.pt, else the latest step checkpoint")
    args = parser.parse_args()

    file_cfg = load_config(args.config)
    device = get_device()
    print(f"Using device: {device}")

    sp = spm.SentencePieceProcessor(model_file=str(Path(file_cfg.tokenizer.model_path)))
    vocab_size = sp.get_piece_size()

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else find_checkpoint(Path(file_cfg.training.checkpoint_dir))
    model, cfg = load_model(checkpoint_path, vocab_size=vocab_size, device=device)

    translated_text = greedy_decode(model, sp, args.text, args.lang, device, cfg.model.max_len)
    print(f"Translated text: {translated_text}")


if __name__ == "__main__":
    main()
