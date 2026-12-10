"""Load the PowerGraph dataset and build train/validation/test loaders."""
import os

import torch
from torch.utils.data import random_split, Subset
from torch_geometric.loader import DataLoader
from dataset import PowerGrid
from torch import default_generator
from utils.parser_utils import arg_parse, get_graph_size_args


def get_dataset(dataset_root, **kwargs):
    """Load one PowerGrid dataset from disk."""
    dataset_name = kwargs.get("dataset_name")
    datatype = kwargs.get("datatype")
    print(f"Loading {dataset_name} dataset...")

    if dataset_name.lower() in list(PowerGrid.names.keys()):
        return PowerGrid(root=dataset_root, name=dataset_name, datatype=datatype)
    else:
        raise ValueError(f"{dataset_name} is not defined.")


def get_dataloader(
    dataset, batch_size, random_split_flag=True, data_split_ratio=None, seed=2
):

    """Split the dataset and return train, validation and test loaders."""
    if not random_split_flag and hasattr(dataset, "supplement"):
        assert "split_indices" in dataset.supplement.keys(), "split idx"
        split_indices = dataset.supplement["split_indices"]
        train_indices = torch.where(split_indices == 0)[0].numpy().tolist()
        dev_indices = torch.where(split_indices == 1)[0].numpy().tolist()
        test_indices = torch.where(split_indices == 2)[0].numpy().tolist()

        train = Subset(dataset, train_indices)
        eval = Subset(dataset, dev_indices)
        test = Subset(dataset, test_indices)
    else:
        num_train = int(data_split_ratio[0] * len(dataset))
        num_eval = int(data_split_ratio[1] * len(dataset))
        num_test = len(dataset) - num_train - num_eval
        
        from functools import partial

        lengths = [num_train, num_eval, num_test]
        indices = torch.randperm(sum(lengths), generator=default_generator.manual_seed(seed)).tolist()
        train_indices = indices[:num_train]
        dev_indices = indices[num_train : num_train + num_eval]
        test_indices = indices[num_train + num_eval:]

    train = Subset(dataset, train_indices)
    eval = Subset(dataset, dev_indices)
    test = Subset(dataset, test_indices)
    
    train_dataset = dataset[train_indices]
    eval_dataset = dataset[dev_indices]
    test_dataset = dataset[test_indices]

    dataloader = dict()
    dataloader["train"] = DataLoader(train, batch_size=batch_size, shuffle=True)
    dataloader["eval"] = DataLoader(eval, batch_size=batch_size, shuffle=False)
    dataloader["test"] = DataLoader(test, batch_size=batch_size, shuffle=False)
    
    return dataloader, train_dataset, eval_dataset, test_dataset


if __name__ == "__main__":
    args = arg_parse()
    args = get_graph_size_args(args)
    data_params = {
        "num_shapes": args.num_shapes,
        "width_basis": args.width_basis,
        "input_dim": args.input_dim,
        "seed": args.seed,
        "test_ratio": args.test_ratio,
        "val_ratio": args.val_ratio,
    }

    dataset = get_dataset(args.data_save_dir, "ieee118", **data_params)

