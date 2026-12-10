"""False data injection attacks on bus measurements and line flows."""
import torch
from pg_attacks import margin, rank_in_graph

FLOW_COLS = [0, 1]


class FeatureBox:
    """Per-feature standard deviation and allowed range from the training data."""
    def __init__(self, train_batch):
        """Compute scales and ranges on the training batch."""
        x, ea = train_batch.x, train_batch.edge_attr[:, FLOW_COLS]
        self.x_std, self.x_lo, self.x_hi = x.std(0), x.min(0).values, x.max(0).values
        self.f_std, self.f_lo, self.f_hi = ea.std(0), ea.min(0).values, ea.max(0).values


def _apply(batch, line_of_edge, dx, dflow):
    """Return node and edge features with the perturbation added."""
    ea = batch.edge_attr.clone()
    ea[:, FLOW_COLS] = ea[:, FLOW_COLS] + dflow[line_of_edge]
    return batch.x + dx, ea


def _clip(batch, line_of_edge, box, dx, dflow, eps, node_mask=None):
    """Keep the perturbation inside the eps box and the allowed range."""
    dx = torch.max(torch.min(dx, eps * box.x_std), -eps * box.x_std)
    dflow = torch.max(torch.min(dflow, eps * box.f_std), -eps * box.f_std)
    if node_mask is not None:
        dx = dx * node_mask[:, None]
    dx = torch.max(torch.min(batch.x + dx, box.x_hi), box.x_lo) - batch.x
    first = _first_direction(batch, line_of_edge)
    base_flow = batch.edge_attr[first][:, FLOW_COLS]
    dflow = torch.max(torch.min(base_flow + dflow, box.f_hi), box.f_lo) - base_flow
    return dx, dflow


def _first_direction(batch, line_of_edge):
    """Index of one directed edge per line."""
    L = int(line_of_edge.max()) + 1
    idx = torch.full((L,), -1, dtype=torch.long, device=line_of_edge.device)
    idx.scatter_reduce_(0, line_of_edge, torch.arange(len(line_of_edge), device=line_of_edge.device),
                        reduce="amin", include_self=False)
    return idx


def model_out(net, batch, line_of_edge, dx, dflow):
    """Model output on perturbed features."""
    x, ea = _apply(batch, line_of_edge, dx, dflow)
    return net(x=x, edge_index=batch.edge_index, edge_attr=ea, batch=batch.batch)


def zeros(batch, line_of_edge):
    """Empty perturbation for nodes and lines."""
    L = int(line_of_edge.max()) + 1
    return (torch.zeros_like(batch.x), torch.zeros(L, len(FLOW_COLS), device=batch.x.device))


def random_noise(batch, line_of_edge, box, eps, seed=0, nodes=True, flows=True):
    """Random +/- eps noise on every measurement."""
    g = torch.Generator(device=batch.x.device).manual_seed(seed)
    dx, dflow = zeros(batch, line_of_edge)
    if nodes:
        dx = (torch.randint(0, 2, dx.shape, generator=g, device=dx.device) * 2 - 1) * eps * box.x_std
    if flows:
        dflow = (torch.randint(0, 2, dflow.shape, generator=g, device=dx.device) * 2 - 1) * eps * box.f_std
    return _clip(batch, line_of_edge, box, dx, dflow, eps)


def pgd(net, batch, line_of_edge, box, eps, steps=20, step_frac=0.25, random_start=True,
        nodes=True, flows=True, node_mask=None, seed=0):
    """Projected gradient descent attack within the eps box."""
    if random_start:
        dx, dflow = random_noise(batch, line_of_edge, box, eps, seed=seed, nodes=nodes, flows=flows)
        dx, dflow = dx * torch.rand_like(dx), dflow * torch.rand_like(dflow)
    else:
        dx, dflow = zeros(batch, line_of_edge)
    if not nodes: dx = torch.zeros_like(dx)
    if not flows: dflow = torch.zeros_like(dflow)
    dx, dflow = _clip(batch, line_of_edge, box, dx, dflow, eps, node_mask)
    best = (dx.clone(), dflow.clone())
    with torch.no_grad():
        best_m = margin(model_out(net, batch, line_of_edge, dx, dflow), batch.y)
    for _ in range(steps):
        dx.requires_grad_(nodes); dflow.requires_grad_(flows)
        m = margin(model_out(net, batch, line_of_edge, dx, dflow), batch.y)
        grads = torch.autograd.grad(m.sum(), [t for t, on in ((dx, nodes), (dflow, flows)) if on])
        with torch.no_grad():
            gi = iter(grads)
            if nodes: dx = dx - step_frac * eps * box.x_std * next(gi).sign()
            if flows: dflow = dflow - step_frac * eps * box.f_std * next(gi).sign()
            dx, dflow = _clip(batch, line_of_edge, box, dx.detach(), dflow.detach(), eps, node_mask)
            m = margin(model_out(net, batch, line_of_edge, dx, dflow), batch.y)
            improve = m < best_m
            node_imp, line_imp = improve[batch.batch], improve[_graph_of_line(batch, line_of_edge)]
            best = (torch.where(node_imp[:, None], dx, best[0]), torch.where(line_imp[:, None], dflow, best[1]))
            best_m = torch.minimum(m, best_m)
    return best


def _graph_of_line(batch, line_of_edge):
    """Graph id of every line."""
    return batch.batch[batch.edge_index[0][_first_direction(batch, line_of_edge)]]


def fgsm(net, batch, line_of_edge, box, eps, **kw):
    """One-step gradient sign attack."""
    return pgd(net, batch, line_of_edge, box, eps, steps=1, step_frac=1.0, random_start=False, **kw)


def sparse_bus_attack(net, batch, line_of_edge, box, k, eps, steps=40):
    """Attack only the k most useful buses of each graph."""
    dx = torch.zeros_like(batch.x, requires_grad=True)
    dflow = torch.zeros(int(line_of_edge.max()) + 1, len(FLOW_COLS), device=batch.x.device)
    m = margin(model_out(net, batch, line_of_edge, dx, dflow), batch.y)
    g, = torch.autograd.grad(m.sum(), dx)
    saliency = (g * box.x_std).abs().sum(1)
    chosen = rank_in_graph(saliency, batch.batch) < k
    best = pgd(net, batch, line_of_edge, box, eps, steps=steps, flows=False, node_mask=chosen.float())
    return best, chosen
