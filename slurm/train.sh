#!/bin/bash
# slurm/train.sh — train the Siamese verifier on 2x A30 with DDP, log to W&B.
#
# Submit via:
#   sbatch --job-name=p4_baseline \
#          --export=ALL,RUN_ID=p4_baseline_20251101,EPOCHS=40,LR=3e-4,BATCH_SIZE=256 \
#          slurm/train.sh
#
# Required env var:
#   RUN_ID       unique tag for this run; checkpoint is saved to runs/$RUN_ID/best_model.pt
#
# Optional env vars (any not listed default to values in train.py:_default_cfg()):
#   EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY, WARMUP_FRAC, VAL_FRAC, SEED,
#   D_MODEL, N_HEADS, N_LAYERS, FF_MULT, DROPOUT, MLP_HIDDEN,
#   AUX_WEIGHT, COS_MARGIN, LABEL_SMOOTHING, GRAD_CLIP, NUM_WORKERS, AMP,
#   PAIR_PATH (override default pair pickle)
#
# Cluster knobs:
#   PROJECT_DIR     project root on the cluster                  (~/project4)
#   VENV_DIR        uv-managed virtualenv                        ($PROJECT_DIR/.venv)
#   NUM_GPUS        torchrun --nproc_per_node                    (2)
#   WANDB_PROJECT   W&B project name                             (project4-driver-verify)
#   WANDB_ENTITY    W&B entity (team/user)                       (unset = personal default)
#   WANDB_MODE      online | offline | disabled                  (online)

#SBATCH -A cs586
#SBATCH -p academic
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --gres=gpu:A30:2
#SBATCH --mem 48G
#SBATCH -t 12:00:00
#SBATCH -o logs/train-%x-%j.out
#SBATCH -e logs/train-%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/project4}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"
NUM_GPUS="${NUM_GPUS:-2}"

if [[ -z "${RUN_ID:-}" ]]; then
    RUN_ID="run_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
    echo "[train] RUN_ID not provided; defaulting to $RUN_ID"
fi
export RUN_ID

# WANDB defaults
export WANDB_PROJECT="${WANDB_PROJECT:-project4-driver-verify}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${WANDB_DIR:-$PROJECT_DIR/runs/$RUN_ID/wandb}"
mkdir -p "$WANDB_DIR"

cd "$PROJECT_DIR"
mkdir -p logs runs/"$RUN_ID"

# Load .env (WANDB_API_KEY, WANDB_PROJECT, WANDB_ENTITY, HF_TOKEN, ...).
# `set -a` auto-exports every variable defined in the sourced file.
if [[ -f "$PROJECT_DIR/.env" ]]; then
    echo "[train] sourcing $PROJECT_DIR/.env"
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.env"
    set +a
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# Speed knobs
export NVIDIA_TF32_OVERRIDE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

echo "[train] $(date)  job=$SLURM_JOB_ID  node=$(hostname)"
echo "[train] RUN_ID=$RUN_ID  NUM_GPUS=$NUM_GPUS"
echo "[train] hyperparam env:"
env | grep -E '^(EPOCHS|BATCH_SIZE|LR|WEIGHT_DECAY|WARMUP_FRAC|VAL_FRAC|SEED|D_MODEL|N_HEADS|N_LAYERS|FF_MULT|DROPOUT|MLP_HIDDEN|AUX_WEIGHT|COS_MARGIN|LABEL_SMOOTHING|GRAD_CLIP|NUM_WORKERS|AMP|PAIR_PATH)=' \
    | sort || true

nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv

torchrun --standalone --nproc_per_node="$NUM_GPUS" main.py train

echo "[train] done. checkpoint: runs/$RUN_ID/best_model.pt"
ls -lh "runs/$RUN_ID/" || true
