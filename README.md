# PowerGraph: replication, attacks and GSAT explanations

This folder gathers all the code of the project in one place. It combines two repositories from the PowerGraph authors (NeurIPS 2024, Datasets and Benchmarks track) with the code written for this project:

- `graph/` comes from **PowerGraph-Graph**. It trains graph neural networks (GNNs) that predict cascading failures in power grids, and it holds my three attack notebooks.
- `xai/` comes from **PowerGraph-XAI**. It holds the authors' explainers, including GSAT, and my notebook that trains GSAT and attacks it.

## What the project does

1. **Replicate the paper.** Train the paper's best GNN for each grid (IEEE24, IEEE39, IEEE118, UK) and each task (binary, multiclass, regression), with 5 seeds, and compare with the paper's Table 5. Result: 9 of the 12 set-ups match or beat the paper.
2. **Attack the trained model.** These attacks are not in the paper. All three target the IEEE24 binary Transformer:
   - **Hiding lines:** fake breaker signals make the model think a working line is out. Hiding one line drops balanced accuracy from 0.982 to 0.173.
   - **False data injection:** measurements are falsified within ε × their standard deviation. At ε = 0.1, 80 % of real cascades are reported as safe.
   - **Poisoning:** label flipping, and a backdoor trigger at bus 20. Only 18 poisoned training graphs make 91 % of triggered cascades look safe.
3. **Explain and attack with GSAT.** Train the authors' GSAT explainer on the IEEE24 multiclass Transformer and check whether its attention finds the lines that really cascade (AUROC 0.926). Then attack the GSAT model with the same attacks.
   - GSAT costs accuracy: balanced accuracy drops from 0.928 to 0.841.
   - GSAT is not robust to the black-box attack.
   - Under false data, its explanation still points at the real cascading lines while the prediction flips. That disagreement could serve as an attack alarm.

## How the pieces fit together

```
raw .mat files (graph/data)
   └─ graph/code/dataset/powergrid.py     one PyG graph per outage: buses = nodes, lines = edges, label, explanation mask
        └─ graph/code/train_gnn.py         trains GCN / GAT / GIN / Transformer → graph/model/<grid>/*_best.pth
             ├─ graph/notebooks/01–03      load a trained model and attack it
             └─ xai/notebooks/gsat_…       fine-tune the same model with GSAT, grade its explanations, attack it
```

## Folder layout

| Path | What it contains |
|---|---|
| `graph/code/train_gnn.py` | Training and testing of one model; saves the best checkpoint and the test scores (`*_scores.json`) |
| `graph/code/gnn/model.py` | The GNN models (GCN, GAT, GIN, Transformer) with max pooling |
| `graph/code/dataset/powergrid.py` | Builds the PowerGraph dataset from the raw `.mat` files |
| `graph/code/gendata.py` | Loads a dataset and builds the 85 / 5 / 10 train / validation / test loaders |
| `graph/code/utils/` | Arguments, paths, file names, graph helpers |
| `graph/code/run_paper_table5.sh` | Trains all 60 Table 5 runs (12 set-ups × 5 seeds) |
| `graph/code/run_regression_retrain.sh` | Retrains the 15 regression runs after the R² fix |
| `graph/notebooks/pg_attack_utils.py` | Loads a trained victim model and runs it on batches |
| `graph/notebooks/pg_attacks.py` | Line-removal attacks: random, greedy gradient, PGD, greedy queries |
| `graph/notebooks/pg_feature_attacks.py` | False data injection: noise, FGSM, PGD, sparse bus attack |
| `graph/notebooks/pg_poison.py` | Label flipping, backdoor trigger, retraining of poisoned models |
| `graph/notebooks/01_line_removal_evasion.ipynb` | Attack 1: hiding lines |
| `graph/notebooks/02_false_data_injection.ipynb` | Attack 2: falsified measurements |
| `graph/notebooks/03_poisoning.ipynb` | Attack 3: poisoning the training data, plus an outlier-scan defence |
| `graph/model/` | Trained checkpoints and scores; `poisoning/` caches the poisoned models; `paper_logs/` has the training logs |
| `graph/Postprocess*.py` | The authors' scripts that collect scores into Excel |
| `xai/src/explainer/gsat.py` | GSAT, the authors' implementation |
| `xai/src/explainer/…` | The authors' other explainers (GNNExplainer, SubgraphX, Saliency, …), unchanged |
| `xai/notebooks/gsat_ieee24_attacks.ipynb` | Trains GSAT, grades its explanations, attacks it |
| `xai/notebooks/Analysis.ipynb` | The authors' analysis notebook, unchanged |
| `xai/model/gsat/` | The trained GSAT model (classifier + extractor) |
| `graph/README_original.md`, `xai/README_original.md` | The authors' original READMEs |

## How to run

Everything uses the Python environment in `graph/.venv`.

Train one model:

```bash
cd graph/code && ../.venv/bin/python train_gnn.py --dataset_name ieee24 --datatype binary --model_name transformer --num_layers 3 --hidden_dim 32 --num_epochs 50 --batch_size 16 --readout max --dropout 0 --weight_decay 0 --seed 0
```

Reproduce all of Table 5 (about 6 hours on one GPU):

```bash
bash graph/code/run_paper_table5.sh
```

Open the notebooks in Jupyter with the `graph/.venv` kernel and run them from their own folder:

- `graph/notebooks/01–03`
- `xai/notebooks/gsat_ieee24_attacks.ipynb`

Their results are already saved inside them, so you can read them without running anything.

## Notes

- **The dataset and the trained weights are not in this repository.** Setup:
  1. Download the PowerGraph dataset from [figshare](https://figshare.com/articles/dataset/PowerGraph/22820534).
  2. Unpack it into `graph/data/`, so that each grid has its own folder (`graph/data/ieee24/ieee24/raw/*.mat`, …).
  3. Create the environment: `python -m venv graph/.venv && graph/.venv/bin/pip install -r graph/requirements.txt`.
  4. Train the models with `graph/code/run_paper_table5.sh`. The notebooks expect the checkpoints in `graph/model/<grid>/`; the GSAT and poisoning notebooks retrain their models if no cached weights are found.
- **The GSAT notebook stubs two packages,** `torch_sparse` and `torch.utils.tensorboard`. The authors' code imports them, but GSAT never uses them, so nothing extra has to be installed.
- **Changes from the authors' code:**
  - Bug fixes so the code runs.
  - Whole-set R² instead of a per-batch R² (the per-batch version broke model selection).
  - ROC AUC computed only over the classes present in the test set.
