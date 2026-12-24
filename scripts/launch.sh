#!/usr/bin/env bash
# Start (or continue) training in a tmux session, so it keeps running after you disconnect.
#
#   bash scripts/launch.sh [config]          default: configs/rtx5090.yaml
#
#   tmux attach -t train                     look at it (detach again: Ctrl+b, then d; NOT Ctrl+C)
#   tail -f checkpoints/train.log            the same output, from the log file
#
# Always runs with --resume latest: continues from the newest local checkpoint, or from latest.pt on the
# hub on a fresh instance, or starts from scratch if there is neither. So after a crash just run it again.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT=$(pwd)
SESSION=train

# uv installed by setup.sh lives in ~/.local/bin
export PATH="$HOME/.local/bin:$PATH"

# --- inside tmux: the actual run -------------------------------------------------------------------
if [[ "${1:-}" == "__run" ]]; then
    CONFIG=$2
    CKPT_DIR=$3
    REPO_ID=$4
    mkdir -p "$CKPT_DIR"
    LOG="$CKPT_DIR/train.log"
    echo "=== $(date '+%Y-%m-%d %H:%M:%S') start: train.py --config $CONFIG --resume latest" | tee -a "$LOG"

    # tee -i: Ctrl+C must not kill tee, otherwise train.py can't print while it saves the last checkpoint
    set +e
    PYTHONUNBUFFERED=1 uv run python train.py --config "$CONFIG" --resume latest 2>&1 | tee -i -a "$LOG"
    STATUS=${PIPESTATUS[0]}
    set -e

    echo | tee -a "$LOG"
    if [[ $STATUS -eq 0 && -f "$CKPT_DIR/model_final.pt" ]]; then
        echo "=== $(date '+%Y-%m-%d %H:%M:%S') DONE. Training finished." | tee -a "$LOG"
        if [[ "$REPO_ID" != "None" ]]; then
            echo "Final weights: https://huggingface.co/$REPO_ID/tree/main/final" | tee -a "$LOG"
            echo "Everything is on the hub -> safe to DESTROY the instance." | tee -a "$LOG"
        else
            echo "No hub repo configured: copy $CKPT_DIR/model_final.pt off the machine before destroying it!" | tee -a "$LOG"
        fi
    else
        echo "=== $(date '+%Y-%m-%d %H:%M:%S') STOPPED (exit code $STATUS)." | tee -a "$LOG"
        echo "Continue with: bash scripts/launch.sh $CONFIG" | tee -a "$LOG"
    fi
    # keep the tmux window open so the output can still be read after attaching
    exec bash
fi

# --- outside tmux: start the session ---------------------------------------------------------------
CONFIG=${1:-configs/rtx5090.yaml}
[[ -f "$CONFIG" ]] || { echo "ERROR: config $CONFIG not found" >&2; exit 1; }
command -v tmux >/dev/null || { echo "ERROR: tmux not installed, run scripts/setup.sh" >&2; exit 1; }
command -v uv >/dev/null || { echo "ERROR: uv not installed, run scripts/setup.sh" >&2; exit 1; }

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "A tmux session '$SESSION' already exists. Look at it with: tmux attach -t $SESSION"
    echo "(if training there has ended, close it with: tmux kill-session -t $SESSION, then run this again)"
    exit 1
fi

# Vast: in SSH mode the template's env vars are only in /etc/environment (via the on-start script)
if [[ -z "${HF_TOKEN:-}" && -f /etc/environment ]]; then
    ENV_TOKEN=$(grep -E '^HF_TOKEN=' /etc/environment | head -1 | cut -d= -f2- | tr -d '"' || true)
    # only export a real value: an empty HF_TOKEN must not shadow a login saved by `hf auth login`
    [[ -n "$ENV_TOKEN" ]] && export HF_TOKEN="$ENV_TOKEN"
fi

read -r CKPT_DIR REPO_ID < <(uv run python -c "
from mini_transformer.config import load_config
cfg = load_config('$CONFIG')
print(cfg.training.checkpoint_dir, cfg.hub.repo_id)")

if [[ "$REPO_ID" != "None" && -z "${HF_TOKEN:-}" ]] && ! uv run python -c "from huggingface_hub import HfApi; HfApi().whoami()" >/dev/null 2>&1; then
    echo "ERROR: hub repo $REPO_ID is configured but there is no HF login. Run: uv run hf auth login" >&2
    exit 1
fi

# -e passes the token as an environment variable (not visible in the command line / ps).
# Without HF_TOKEN the login from `hf auth login` is used.
TMUX_ENV=()
[[ -n "${HF_TOKEN:-}" ]] && TMUX_ENV=(-e "HF_TOKEN=$HF_TOKEN")
tmux new-session -d -s "$SESSION" -c "$REPO_ROOT" ${TMUX_ENV[@]+"${TMUX_ENV[@]}"} \
    "bash '$REPO_ROOT/scripts/launch.sh' __run '$CONFIG' '$CKPT_DIR' '$REPO_ID'"

echo "Training started in tmux session '$SESSION' (config $CONFIG)."
echo
echo "  tmux attach -t $SESSION           watch it   (detach: Ctrl+b, then d -- NOT Ctrl+C)"
echo "  tail -f $CKPT_DIR/train.log    same output from the log file"
echo "  nvidia-smi                        GPU usage"
if [[ "$REPO_ID" != "None" ]]; then
    echo "  https://huggingface.co/$REPO_ID/commits/main   progress from anywhere (step, loss, hours in each commit title)"
fi
