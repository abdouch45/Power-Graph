# Reproduction of PowerGraph Table 5 (graph-level), 5 seeds [0,100,300,700,1000]
Settings: 50 epochs, batch 16, lr 1e-3, max readout, dropout 0, weight decay 0, 85/5/10 split.
Classification = test balanced accuracy; regression = test MSE. Mean ± std (population std).

| Grid | Task | Model | Paper | Ours |
|---|---|---|---|---|
| IEEE24 | binary | Transformer 3L/32 | 0.9828 ± 0.0056 | 0.9852 ± 0.0032 |
| IEEE24 | multiclass | Transformer 3L/32 | 0.9828 ± 0.0056 | 0.9821 ± 0.0030 |
| IEEE24 | regression | GIN 3L/32 | 7.82e-4 ± 1.62e-4 | 7.17e-4 ± 4.75e-4 |
| IEEE39 | binary | Transformer 3L/32 | 0.9880 ± 0.0020 | 0.9753 ± 0.0105 |
| IEEE39 | multiclass | Transformer 3L/32 | 0.9765 ± 0.0064 | 0.9616 ± 0.0157 |
| IEEE39 | regression | Transformer 2L/16 | 6.31e-5 ± 1.86e-5 | 8.89e-5 ± 5.35e-5 |
| UK | binary | GIN 3L/32 | 0.9951 ± 0.0022 | 0.9933 ± 0.0031 |
| UK | multiclass | GIN 2L/32 | 0.9845 ± 0.0019 | 0.9791 ± 0.0068 |
| UK | regression | Transformer 3L/32 | 1.07e-3 ± 3.47e-4 | 5.83e-4 ± 4.37e-4 |
| IEEE118 | binary | GIN 3L/32 | 0.9982 ± 0.0006 | 0.9993 ± 0.0003 |
| IEEE118 | multiclass | GIN 3L/32 | 0.9962 ± 0.0014 | 0.9956 ± 0.0006 |
| IEEE118 | regression | GIN 3L/32 | 2.99e-6 ± 3.19e-6 | 2.37e-6 ± 2.58e-6 |

Per-seed scores: model/<grid>/*_scores.json. Training logs: model/paper_logs/.

## Regression R2 (computed over the whole test set; the paper does not report R2)
| Grid | R2 mean ± std | per seed [0,100,300,700,1000] |
|---|---|---|
| IEEE24 | 0.599 ± 0.236 | 0.888 0.536 0.531 0.815 0.226 |
| IEEE39 | 0.643 ± 0.289 | 0.859 0.819 0.779 0.681 0.077 |
| UK | 0.755 ± 0.170 | 0.796 0.930 0.928 0.622 0.500 |
| IEEE118 | 0.607 ± 0.263 | 0.201 0.629 0.931 0.830 0.445 |
Checkpoints were selected with the old per-batch validation R2; new training runs select with whole-set R2.
