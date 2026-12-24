#!/usr/bin/env bash
# One-time setup on a fresh Vast.ai instance (or any Linux box with an NVIDIA GPU).
#
#   git clone https://github.com/GlStep/mini_transformer.git && cd mini_transformer
#   bash scripts/setup.sh
#
# Hugging Face login: run `uv run hf auth login` once on the instance (or set HF_TOKEN in the environment).
# Safe to run again: steps that are already done are skipped.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT=$(pwd)

step() { echo; echo "==> $*"; }
fail() { echo "ERROR: $*" >&2; exit 1; }

# Vast: in SSH mode the template's env vars are only in /etc/environment (via the on-start script)
if [[ -z "${HF_TOKEN:-}" && -f /etc/environment ]]; then
    ENV_TOKEN=$(grep -E '^HF_TOKEN=' /etc/environment | head -1 | cut -d= -f2- | tr -d '"' || true)
    [[ -n "$ENV_TOKEN" ]] && export HF_TOKEN="$ENV_TOKEN"
fi

step "GPU"
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found, is this a GPU instance?"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CUDA_MAX=$(nvidia-smi | grep -oE 'CUDA Version: [0-9.]+' | grep -oE '[0-9.]+' || echo "?")
echo "Driver supports CUDA up to: $CUDA_MAX (torch from uv.lock needs >= 13.0)"

step "Disk"
df -h "$REPO_ROOT" | tail -1
FREE_GB=$(df -Pk "$REPO_ROOT" | tail -1 | awk '{print int($4 / 1024 / 1024)}')
if (( FREE_GB < 30 )); then
    echo "WARNING: only ${FREE_GB} GB free. venv (~8 GB) + data (~4 GB) + checkpoints (~4 GB) need ~20 GB, more is safer."
fi

step "Tools (uv, tmux)"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # shellcheck disable=SC1091
    source "$HOME/.local/bin/env"
fi
uv --version
if ! command -v tmux >/dev/null; then
    apt-get update -qq && apt-get install -y -qq tmux
fi
tmux -V

step "Python environment (uv sync from uv.lock)"
uv sync --locked

step "PyTorch + CUDA check"
uv run python - <<'EOF'
import torch
print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: torch.cuda.is_available() is False (driver too old for this torch build?)")
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print(f"GPU: {name}, compute capability {cap[0]}.{cap[1]}, arch list {torch.cuda.get_arch_list()}")
# actually run a kernel: fails here if the torch build has no kernels for this GPU (e.g. sm_120 on a 5090)
x = torch.randn(1024, 1024, device="cuda")
torch.cuda.synchronize()
print(f"matmul OK: {(x @ x).sum().item():.1f}")
EOF

step "Hugging Face login"
# works with HF_TOKEN or with a token saved by `hf auth login` (~/.cache/huggingface/token)
if ! uv run python -c "
from huggingface_hub import HfApi
print('logged in as', HfApi().whoami()['name'])" 2>/dev/null; then
    echo "WARNING: not logged in to Hugging Face, checkpoints can't be pushed to the hub."
    echo "         Run: uv run hf auth login   (paste a write token when asked, the input stays hidden)"
fi

step "Data (download + preprocess, skipped if already there)"
PAIRS=$(uv run python -c "from mini_transformer.config import load_config; print(' '.join(load_config('config.yaml').data.pairs))")
MISSING=0
for pair in $PAIRS; do
    [[ -d "data/processed/$pair" ]] || MISSING=1
done
if (( MISSING )); then
    uv run python data/download.py
    uv run python data/preprocess.py
else
    echo "data/processed already has: $PAIRS"
fi

step "Tokenizer (from git, must not be retrained here)"
uv run python -c "
import sentencepiece as spm
from mini_transformer.config import load_config
cfg = load_config('config.yaml')
sp = spm.SentencePieceProcessor(model_file=cfg.tokenizer.model_path)
assert sp.get_piece_size() == cfg.tokenizer.vocab_size, (sp.get_piece_size(), cfg.tokenizer.vocab_size)
print('vocab size', sp.get_piece_size(), 'OK')"

echo
echo "Setup done. Next:"
echo "  uv run python scripts/smoke_test.py --config configs/rtx5090.yaml   # ~5 min: memory, speed, hub push + resume"
echo "  bash scripts/launch.sh configs/rtx5090.yaml                          # the real run, in tmux"
