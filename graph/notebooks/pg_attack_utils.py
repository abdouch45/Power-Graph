"""Shared helpers for the attack notebooks: load the victim and run it on batches."""
import os, sys, contextlib, io

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(REPO, "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch
from torch_geometric.explain.algorithm.utils import set_masks, clear_masks

from utils.parser_utils import arg_parse, create_args_group, get_data_args, fix_random_seed
from gendata import get_dataset
from gnn.model import get_gnnNets


def load_victim(grid="ieee24", task="binary", model="transformer", layers=3, hidden=32, seed=0,
                device=None):
    """Rebuild a trained model, load its checkpoint and return it with the data split."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    argv = ["x", "--dataset_name", grid, "--datatype", task, "--model_name", model,
            "--num_layers", str(layers), "--hidden_dim", str(hidden), "--seed", str(seed),
            "--batch_size", "16", "--readout", "max", "--dropout", "0", "--weight_decay", "0"]
    old, sys.argv = sys.argv, argv
    try:
        parser, args = arg_parse()
    finally:
        sys.argv = old
    fix_random_seed(seed)
    groups = create_args_group(parser, args)
    groups["model_params"]["graph_regression"] = str(task == "regression")
    with contextlib.redirect_stdout(io.StringIO()):
        ds = get_dataset(dataset_root=os.path.join(args.data_save_dir, grid), **groups["dataset_params"])
    ds.data.x = ds.data.x.float()
    ds.data.y = ds.data.y.squeeze().float() if task == "regression" else ds.data.y.squeeze().long()
    with contextlib.redirect_stdout(io.StringIO()):
        args = get_data_args(ds, args)
    net = get_gnnNets(args.num_node_features, args.num_classes, groups["model_params"], task == "regression")
    net.factory = lambda: get_gnnNets(args.num_node_features, args.num_classes, groups["model_params"], task == "regression")
    ckpt = os.path.join(REPO, "model", grid, f"{grid}_{model}_{task}_{layers}l_{hidden}h_{seed}s_best.pth")
    net.load_state_dict(torch.load(ckpt, map_location=device)["net"])
    net.to(device).eval()

    n = len(ds)
    n_tr, n_va = int(0.85 * n), int(0.05 * n)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return net, ds, perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:], device


def as_batch(ds, idx, device):
    """Merge the selected graphs into one batch."""
    return Batch.from_data_list([ds[i] for i in idx]).to(device)


def line_index(batch):
    """Map each directed edge to its power line and each line to its graph."""
    E = batch.edge_index.size(1)
    ptr = batch._slice_dict["edge_index"].to(batch.edge_index.device)
    g_of_edge = torch.repeat_interleave(torch.arange(len(ptr) - 1, device=ptr.device), ptr.diff())
    pos = torch.arange(E, device=ptr.device) - ptr[g_of_edge]
    half = (ptr.diff() // 2)[g_of_edge]
    local_line = torch.where(pos < half, pos, pos - half)
    line_ptr = torch.cat([ptr.new_zeros(1), (ptr.diff() // 2).cumsum(0)])
    line_of_edge = line_ptr[g_of_edge] + local_line
    g_of_line = torch.repeat_interleave(torch.arange(len(ptr) - 1, device=ptr.device), ptr.diff() // 2)
    return line_of_edge, g_of_line


@torch.no_grad()
def predict(net, batch, keep_line=None, line_of_edge=None, x=None):
    """Model output with some lines removed and optional new node features."""
    ei, ea, b = batch.edge_index, batch.edge_attr, batch.batch
    if keep_line is not None:
        keep = keep_line[line_of_edge]
        ei, ea = ei[:, keep], ea[keep]
    return net(x=batch.x if x is None else x, edge_index=ei, edge_attr=ea, batch=b)


def forward_soft(net, batch, line_weight, line_of_edge, x=None):
    """Model output with lines weighted between 0 and 1 (differentiable)."""
    w = line_weight[line_of_edge]
    set_masks(net, w, batch.edge_index, apply_sigmoid=False)
    try:
        return net(x=batch.x if x is None else x, edge_index=batch.edge_index,
                   edge_attr=batch.edge_attr, batch=batch.batch)
    finally:
        clear_masks(net)
