# PowerGraph-graph
# Benchmarking GNN datasets for PowerGrids- graph-level tasks

Traditional methods for simulating cascading failures in power grids are computationally expensive and use historical blackout datasets that are scarce and incomplete. To address this limitation, we propose to use machine learning models, specifically Graph Neural Networks (GNNs), to instantly detect cascading failures from the pre-outage state of the system. The lack of publicly available GNN datasets for power grid applications has motivated us to develop a new graph dataset. This dataset, designed for graph-level tasks and ranging in size from small to medium, fills a gap in the OGB taxonomy for graph datasets. It is tailored to the society domain, where no public GNN graph property prediction datasets are currently available. Furthermore, we provide explainability masks. Currently, no real graph dataset for graph-level application can be used to benchmark explainability models.

With the InMemoryDatasets Class, we generate the GNN datasets for the UK, IEEE24, IEEE39, IEEE118 power grids. We use **InMemoryDataset** class of Pytorch Geometric.

## Installation

**Requirements:** Linux, Python 3.10+ (tested with 3.12), CPU or NVIDIA GPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code is tested with torch 2.15 and torch_geometric 2.8. The GPU is used automatically when `torch.cuda.is_available()` is true.

## Getting the data

The data is on [figshare](https://figshare.com/articles/dataset/PowerGraph/22820534). The figshare page has **two** datasets. This repository needs the **cascading-failure (graph-level)** one:

| File on figshare | Content | Used here? |
| --- | --- | --- |
| `dataset_cascades.zip` (~58 MB, ~2.8 GB unzipped) | Cascading failures, graph-level labels (`Bf.mat`, `blist.mat`, ...) | **Yes** |
| `dataset_pf_opf.zip` (~790 MB) | Power flow / OPF, node-level (`X.mat`, `Y_polar.mat`, ...) | No (it belongs to the node-level PowerGraph repository) |

Download it and extract it into `data/` at the repository root:

```bash
wget -O dataset_cascades.zip "https://ndownloader.figshare.com/files/50083479"
unzip dataset_cascades.zip
mv dataset_cascades data
```

The code expects this layout (the grid name is repeated on purpose):

```
.
├── code/
├── data/
│   ├── ieee24/ieee24/raw/*.mat
│   ├── ieee39/ieee39/raw/*.mat
│   ├── ieee118/ieee118/raw/*.mat
│   └── uk/uk/raw/*.mat
└── model/          # created automatically; trained models and results go here
```

Each `raw/` folder contains:

- `blist.mat`: branch list (edge index)
- `Bf.mat`: node features (net active power at bus $P_{net}$, net apparent power at bus $S_{net}$, voltage magnitude $V$)
- `Ef.mat`: edge features (active power flow $P_{i,j}$, reactive power flow $Q_{i,j}$, line reactance $X_{i,j}$, line rating $lr_{i,j}$)
- `of_bi.mat`: binary labels ($DNS=0$ or $DNS\neq0$)
- `of_mc.mat`: multi-class labels (see Table 3 in 'PowerGraph: A power grid benchmark dataset for graph neural networks')
- `of_reg.mat`: regression labels ($DNS$, demand not served in MW)
- `exp.mat`: ground-truth explanation masks (edges that failed during the cascade)

The first time you run a grid/task combination, the `.mat` files are converted into a PyTorch Geometric dataset. The result is cached in `processed_b/`, `processed_m/` or `processed_r/` next to `raw/`, so later runs start quickly.

## Dataset description

| Dataset    |     Name     | Description                    |
| ---------- | :----------: | ------------------------------ |
| IEEE-24    |   `ieee24`   | IEEE-24 (Powergrid dataset)    |
| IEEE-39    |   `ieee39`   | IEEE-39 (Powergrid dataset)    |
| IEEE-118   |  `ieee118`   | IEEE-118 (Powergrid dataset)   |
| UK         |     `uk`     | UK (Powergrid dataset)         |

We have created a graph dataset that models cascading failure events, which are the main cause of blackouts in power grids. To generate a comprehensive dataset for different power grids, we used a physics-based cascading failure model called Cascades. This model simulates how failures propagate in the IEEE24, IEEE39, IEEE118 and UK power grids. The output of the model is the final demand not being served (DNS). Our dataset consists of a large set of power grid states, representing the operating conditions before an outage, and is linked to an initial triggering outage (one or more failed elements). Each power grid state is represented as a graph, with a graph-level label assigned based on the results of the physics-based model. The dataset is designed for various graph-level tasks, such as multi-class classification, binary classification, and regression. Bus and branches are the elements of a power grid, buses include loads and generators which represent the nodes of the graph, while branches include transmission lines and transformers which represent the edges of the graph. We provide three features per node: net active power, net apparent power and voltage magnitude. While the features per edge are four: active power flow, reactive power flow, line reactance and line rating.

## Training a GNN

Run the commands from the `code/` folder.

**One training run:**

```bash
cd code
python train_gnn.py --dataset_name ieee24 --datatype binary --model_name gin
```

Main arguments:

| Argument | Values | Default |
| --- | --- | --- |
| `--dataset_name` | `ieee24`, `ieee39`, `ieee118`, `uk` | `ieee118` |
| `--datatype` | `binary`, `multiclass`, `regression` | `multiclass` |
| `--model_name` | `gcn`, `gat`, `gin`, `transformer` | `transformer` |
| `--num_epochs` | int | `20` |
| `--hidden_dim` / `--num_layers` | int | `20` / `3` |
| `--batch_size` / `--lr` | int / float | `8` / `0.001` |
| `--seed` | int | `800` |

All defaults are in `code/utils/parser_utils.py`. The data is split 85% train, 5% validation and 10% test.

**Full benchmark from the paper** (4 grids × 3 tasks × 4 models × 5 seeds = 240 runs, 3 layers, hidden dim 16):

```bash
cd code
python train_gnn.py --run_all
```

### Outputs

Everything is written to `model/<grid>/`, with file names like `<grid>_<model>_<task>_<layers>l_<hidden>h_<seed>s`:

- `*_best.pth` / `*_latest.pth`: model checkpoints
- `*_scores.json`: test metrics
- `summary*.xlsx`: test predictions and metrics (accuracy, balanced accuracy, F1, ROC AUC, precision and recall for classification; MSE and R² for regression)

**Note:** if a `*_best.pth` already exists for a configuration, training is skipped and that model is only tested. Delete the checkpoint to retrain it.

`Postprocess.py` and `Postprocess_grid.py` collect the Excel summaries into result tables. Edit the hard-coded `models_path` at the top of each one before running it.

### How the code is organised

- `code/train_gnn.py`: entry point; training, evaluation and test loop
- `code/gendata.py`: loads the dataset and builds the train/val/test data loaders
- `code/dataset/powergrid.py`: `PowerGrid` InMemoryDataset that turns the `.mat` files into graphs (failed lines are removed; each edge is stored in both directions)
- `code/gnn/model.py`: GCN, GAT, GIN(E) and Transformer models with a pooling readout
- `code/utils/`: argument parsing, paths, and helpers

## License

This work is licensed under a CC BY 4.0 license.
