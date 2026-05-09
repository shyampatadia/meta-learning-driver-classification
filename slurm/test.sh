#!/bin/bash
# slurm/test.sh — score a trained checkpoint on validation pairs.
#
# Submit via (single run):
#   sbatch --job-name=p4_test_baseline \
#          --export=ALL,RUN_ID=p4_baseline_20251101,TEST_DIR=data \
#          slurm/test.sh
#
# Submit via (ensemble — comma-separated paths relative to PROJECT_DIR):
#   sbatch --export=ALL,CKPT_PATH=runs/run_a/best_model.pt,runs/run_b/best_model.pt,TEST_DIR=data \
#          slurm/test.sh

#SBATCH -A cs586
#SBATCH -p academic
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --mem 16G
#SBATCH -t 00:30:00
#SBATCH -o logs/test-%x-%j.out
#SBATCH -e logs/test-%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/project4}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"
TEST_DIR="${TEST_DIR:-data}"

cd "$PROJECT_DIR"
mkdir -p logs

if [[ -f "$PROJECT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.env"
    set +a
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "[test] $(date)  job=$SLURM_JOB_ID  node=$(hostname)"
echo "[test] RUN_ID=${RUN_ID:-unset}  CKPT_PATH=${CKPT_PATH:-unset}  TEST_DIR=$TEST_DIR"

python main.py test --test_dir="$TEST_DIR"
