# mini_transformer

A Transformer encoder-decoder for multilingual machine translation, written **from scratch in PyTorch**.
Attention, multi-head splitting, masks, positional encodings, encoder/decoder layers and the training loop
are all handwritten. No `nn.Transformer`, no `scaled_dot_product_attention`, no mixed precision or
`torch.compile`. Writing the model by hand is the point of the project.

One model translates between **English, German, Russian and Chinese**. It was trained on
[OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) (de-en, en-ru, en-zh, both directions) on a rented RTX 5090.

## Weights

The trained checkpoint is on Hugging Face: **[glstep/mini-transformer](https://huggingface.co/glstep/mini-transformer)**

| File | Contents |
|---|---|
| `latest.pt` (~740 MB) | full training checkpoint: model weights, optimizer + LR scheduler state, RNG state, loss history and the config it was trained with |

Download it and translate:

```bash
uv run hf download glstep/mini-transformer latest.pt --local-dir checkpoints
uv run python translate.py "Wo ist der nächste Bahnhof?" --lang en --checkpoint checkpoints/latest.pt
```

The checkpoint goes with the tokenizer committed in this repo (`tokenizer/trained/spm.model`).
It does not work with any other tokenizer.

## Results so far

Trained for **9.15 h on one RTX 5090**: 258,773 steps at batch size 128, about 6 epochs over ~5.5M sentence pairs.

Validation loss (cross-entropy with label smoothing 0.1) after each epoch:

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Val loss | 5.57 | 5.03 | 4.77 | 4.60 | 4.49 | 4.40 |

The loss still went down after every epoch, so the model was not overfitting yet.

Sample outputs (greedy decoding, not cherry-picked):

| Source | Target | Output |
|---|---|---|
| Wo ist der nächste Bahnhof? | en | Where's the next station? |
| The weather is nice today. | de | Das Wetter ist heute nett. |
| Я люблю читать книги. | en | I love book. |
| Ich habe heute keine Zeit, aber morgen komme ich gerne vorbei. | en | I'm not going to be over, but I'm going to be over tomorrow. |
| The weather is nice today. | ru | Продавно сегодня хорошие. |
| The weather is nice today. | zh | 今天是好运气 |

Translations into English and German are already usable for short sentences. Russian and Chinese as target
languages are weaker. A proper evaluation (BLEU / chrF on the OPUS-100 test sets) is still to come.

## Model

The architecture is "Transformer-base" from *Attention Is All You Need*, with a few changes:

| | |
|---|---|
| Parameters | 60.6M |
| Layers | 6 encoder + 6 decoder |
| d_model / heads / d_ff | 512 / 8 / 2048 |
| Normalization | Pre-LayerNorm, plus a final LayerNorm after the encoder and after the decoder |
| Positional encoding | sinusoidal |
| Embeddings | one embedding shared by encoder, decoder and the output projection (tied weights), scaled by √d_model |
| Max sequence length | 96 tokens |
| Dropout | 0.1 |

**Multilingual:** a target-language tag is put in front of the source sentence (`<2en>`, `<2de>`, `<2ru>`, `<2zh>`).
The decoder learns to answer in that language. All four languages share one vocabulary.

**Tokenizer:** SentencePiece BPE, 32k vocabulary, trained on the full training data, with `byte_fallback`
so that rare Chinese characters never become `<unk>`.

**Training:** Adam (β = 0.9 / 0.98, ε = 1e-9) with the inverse-square-root ("Noam") schedule and 8,000 warmup steps,
label smoothing 0.1, gradient clipping at 1.0, plain FP32.

## Project layout

```
src/mini_transformer/
  model/                attention, feed-forward, positional encoding, encoder/decoder layers, Transformer
  data/dataset.py       tokenized translation dataset + padding collate
  config.py             YAML config -> dataclasses
  checkpoint.py         atomic, resumable checkpoints with pruning
  hub.py                background checkpoint upload to / download from Hugging Face
data/
  download.py           download OPUS-100 pairs
  preprocess.py         normalize, filter by length ratio, deduplicate
tokenizer/
  train_tokenizer.py    train the SentencePiece model
  trained/spm.model     the trained tokenizer (committed)
train.py                training: resume, time limit, graceful stop, Hub sync
translate.py            greedy-decoding translation from the command line
config.yaml             small config for local runs (Mac / MPS)
configs/rtx5090.yaml    the full-size config used for the cloud run
scripts/                cloud setup, smoke test, launcher, tokenizer check
tests/                  unit tests for every model component and the checkpoints
```

## Usage

Everything runs through [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest                           # run the tests

uv run python data/download.py          # download OPUS-100 (pairs set in config.yaml)
uv run python data/preprocess.py
uv run python tokenizer/train_tokenizer.py   # only if you want a new tokenizer; one is already committed

uv run python train.py                  # small model, config.yaml
uv run python train.py --config configs/rtx5090.yaml --resume latest

uv run python translate.py "Hello, how are you?" --lang de
```

Useful `train.py` options:

- `--resume latest` continues from the newest local checkpoint. If there is none, it downloads `latest.pt` from the Hub repo.
- `--resume hub` always continues from the Hub copy.
- `--max-steps N` stops after N steps (for testing).
- `Ctrl+C` / `SIGTERM` saves a checkpoint and exits cleanly. Resuming continues at the exact batch.
- `training.max_hours` in the config is a time limit that counts across resumes.

## Training on a rented GPU (Vast.ai)

The scripts in `scripts/` make a fresh instance ready to train with as little setup as possible:

```bash
git clone https://github.com/GlStep/mini_transformer.git && cd mini_transformer
bash scripts/setup.sh                   # uv, tmux, dependencies, CUDA check, data download + preprocessing
uv run hf auth login                    # Hugging Face token (hidden input), so checkpoints can be uploaded
uv run python scripts/smoke_test.py     # memory at worst-case batch, speed / time per epoch, save + resume via Hub
bash scripts/launch.sh                  # starts training in a tmux session named "train"
```

- Checkpoints are saved locally every 2,000 steps. Every 30 minutes the newest one is uploaded to the Hub as `latest.pt`.
  Each upload's commit message contains the current train loss, val loss, hours trained and epoch,
  so you can follow the run from the Hugging Face commit history.
- If the instance dies, start a new one and run `bash scripts/launch.sh` again. It continues from the Hub checkpoint.
- Reattach to the run with `tmux attach -t train`. Inside the tmux session that Vast opens for SSH, use `tmux switch-client -t train` instead.
  The log is written to `checkpoints/train.log`.
