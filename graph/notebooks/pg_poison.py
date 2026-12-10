"""Poisoning helpers: retrain models on label-flipped or backdoored training data."""
import os, time, copy
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

POISON_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "poisoning")


def train(factory, graphs, device, seed=0, epochs=40, batch_size=64, lr=1e-3, cache=None, log=False):
    """Train a fresh victim-like model on a list of graphs, cached on disk."""
    torch.manual_seed(seed)
    net = factory().to(device)
    path = os.path.join(POISON_DIR, cache) if cache else None
    if path and os.path.exists(path):
        net.load_state_dict(torch.load(path, map_location=device)); return net.eval()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        for b in loader:
            b = b.to(device)
            opt.zero_grad()
            F.nll_loss(net(x=b.x, edge_index=b.edge_index, edge_attr=b.edge_attr, batch=b.batch), b.y).backward()
            opt.step()
        sched.step()
        if log and (ep + 1) % 10 == 0:
            print(f"  epoch {ep + 1}/{epochs}  {time.time() - t0:.0f}s")
    net.eval()
    if path:
        os.makedirs(POISON_DIR, exist_ok=True); torch.save(net.state_dict(), path)
    return net


def flip_labels(graphs, rate, only_class=None, seed=0):
    """Flip a share of the training labels (optionally only one class)."""
    g = torch.Generator().manual_seed(seed)
    pool = [i for i, d in enumerate(graphs) if only_class is None or int(d.y) == only_class]
    chosen = torch.randperm(len(pool), generator=g)[: int(round(rate * len(pool)))].tolist()
    out = list(graphs)
    for j in chosen:
        i = pool[j]; d = graphs[i].clone(); d.y = 1 - d.y; out[i] = d
    return out, len(chosen)


def add_trigger(d, trigger):
    """Stamp the backdoor trigger on a graph's bus measurements."""
    d = d.clone(); d.x = d.x.clone()
    for bus, values in trigger.items():
        d.x[bus] = torch.as_tensor(values, dtype=d.x.dtype)
    return d


def backdoor(graphs, rate, trigger, seed=0):
    """Add the trigger to some cascade graphs and relabel them as safe."""
    g = torch.Generator().manual_seed(seed)
    pool = [i for i, d in enumerate(graphs) if int(d.y) == 1]
    n = min(int(round(rate * len(graphs))), len(pool))
    chosen = torch.randperm(len(pool), generator=g)[:n].tolist()
    out = list(graphs)
    for j in chosen:
        i = pool[j]; d = add_trigger(graphs[i], trigger); d.y = torch.zeros_like(d.y); out[i] = d
    return out, n
