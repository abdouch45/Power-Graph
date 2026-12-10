#!/bin/bash
# Reproduce Table 5 of the PowerGraph paper (graph-level tasks):
# the best model per grid/task, 5 seeds each, with the paper's training settings.
#
# Usage (from anywhere):   bash code/run_paper_table5.sh [parallel_jobs]
# Progress:                model/paper_logs/progress.txt (one "done" line per run, 60 in total)
# Runs whose *_best.pth already exists are only re-tested (that takes seconds).

set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="$REPO/.venv/bin/python"
JOBS="${1:-6}"
LOG="$REPO/model/paper_logs"
mkdir -p "$LOG"
cd "$REPO/code"

# Refuse to start on CPU: the paper's runs would take days without a GPU.
if ! "$PY" -c "import torch, sys; torch.zeros(1, device='cuda'); sys.exit(0)" 2>/dev/null; then
    echo "CUDA is not working (torch cannot use the GPU). Fix the NVIDIA driver first." >&2
    exit 1
fi

# grid  task  model  layers  hidden   (Table 5 of the paper)
CONFIGS="
ieee24  binary     transformer 3 32
ieee24  multiclass transformer 3 32
ieee24  regression gin         3 32
ieee39  binary     transformer 3 32
ieee39  multiclass transformer 3 32
ieee39  regression transformer 2 16
uk      binary     gin         3 32
uk      multiclass gin         2 32
uk      regression transformer 3 32
ieee118 binary     gin         3 32
ieee118 multiclass gin         3 32
ieee118 regression gin         3 32
"

echo "== building dataset caches $(date +%T)"
echo "$CONFIGS" | while read -r g t m l h; do
    [ -z "$g" ] && continue
    "$PY" -W ignore -c "
import os, sys; sys.argv = ['x']
from gendata import get_dataset
from utils.path import DATA_DIR
get_dataset(os.path.join(DATA_DIR, '$g'), dataset_name='$g', datatype='$t')" > /dev/null 2>&1 \
        && echo "cache ok $g $t $(date +%T)" || echo "CACHE FAILED $g $t"
done

echo "== training $(date +%T)"
echo "$CONFIGS" | while read -r g t m l h; do
    [ -z "$g" ] && continue
    for s in 0 100 300 700 1000; do echo "$g $t $m $l $h $s"; done
done | xargs -P "$JOBS" -L 1 bash -c '
    name="$1_$2_$3_$4l_$5h_$6s"
    "$0" -u -W ignore train_gnn.py --dataset_name "$1" --datatype "$2" --model_name "$3" \
        --num_layers "$4" --hidden_dim "$5" --seed "$6" \
        --num_epochs 50 --batch_size 16 --readout max --dropout 0 --weight_decay 0 \
        > "'"$LOG"'/$name.log" 2>&1 \
        && echo "done $1 $2 $3 seed $6 $(date +%T)" || echo "FAILED $1 $2 $3 seed $6"
' "$PY"
echo "== all done $(date +%T)"
