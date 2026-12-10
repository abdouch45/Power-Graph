#!/bin/bash
# Retrain the 15 Table 5 regression runs (whole-set R2 for model selection).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"; PY="$REPO/.venv/bin/python"; LOG="$REPO/model/paper_logs/regression_retrain"
mkdir -p "$LOG"; cd "$REPO/code"
"$PY" -c "import torch; torch.zeros(1, device='cuda')" 2>/dev/null || { echo "CUDA not working" >&2; exit 1; }
echo "== start $(date +%T)"
printf '%s\n' "ieee118 gin 3 32" "uk transformer 3 32" "ieee39 transformer 2 16" "ieee24 gin 3 32" | while read -r g m l h; do
  for s in 0 100 300 700 1000; do echo "$g $m $l $h $s"; done; done | xargs -P "${1:-6}" -L 1 bash -c '
  "$0" -u -W ignore train_gnn.py --dataset_name "$1" --datatype regression --model_name "$2" --num_layers "$3" --hidden_dim "$4" --seed "$5" \
    --num_epochs 50 --batch_size 16 --readout max --dropout 0 --weight_decay 0 > "'"$LOG"'/$1_$5.log" 2>&1 \
    && echo "done $1 seed $5 $(date +%T)" || echo "FAILED $1 seed $5"' "$PY"
echo "== all done $(date +%T)"
