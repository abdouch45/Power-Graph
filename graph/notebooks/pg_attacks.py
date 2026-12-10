"""Line-removal attacks: hide k lines per graph to flip the prediction."""
import torch
import torch.nn.functional as F
from torch_geometric.utils import scatter
from pg_attack_utils import predict, forward_soft


def margin(logp, y):
    """Classification margin per graph (negative means misclassified)."""
    true = logp.gather(1, y.view(-1, 1)).squeeze(1)
    other = logp.clone()
    other.scatter_(1, y.view(-1, 1), float("-inf"))
    return true - other.max(1).values


def rank_in_graph(score, g_of_line):
    """Rank of each line's score inside its own graph."""
    order = torch.argsort(score, descending=True, stable=True)
    order = order[torch.argsort(g_of_line[order], stable=True)]
    counts = torch.bincount(g_of_line)
    start = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=order.device) - start[g_of_line[order]]
    return rank


def topk_removal(score, g_of_line, k):
    """Keep-mask that removes the k highest-scoring lines per graph."""
    return rank_in_graph(score, g_of_line) >= k


def random_removal(batch, g_of_line, k, seed=0):
    """Remove k random lines per graph."""
    gen = torch.Generator(device=g_of_line.device).manual_seed(seed)
    score = torch.rand(g_of_line.numel(), generator=gen, device=g_of_line.device)
    return topk_removal(score, g_of_line, k)


@torch.no_grad()
def greedy_query_removal(net, batch, line_of_edge, g_of_line, k):
    """Black-box attack: try every line and remove the most harmful one, k times."""
    keep = torch.ones_like(g_of_line, dtype=torch.bool)
    counts = torch.bincount(g_of_line)
    start = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    local = torch.arange(len(g_of_line), device=g_of_line.device) - start[g_of_line]
    G = len(counts)
    for _ in range(k):
        best_m = torch.full((G,), float("inf"), device=keep.device)
        best_line = torch.full((G,), -1, dtype=torch.long, device=keep.device)
        for j in range(int(counts.max())):
            cand = (local == j) & keep
            if not cand.any():
                continue
            trial = keep & ~cand
            m = margin(predict(net, batch, trial, line_of_edge), batch.y)
            g_c = g_of_line[cand]
            better = m[g_c] < best_m[g_c]
            best_m[g_c[better]] = m[g_c[better]]
            best_line[g_c[better]] = cand.nonzero().squeeze(1)[better]
        keep[best_line[best_line >= 0]] = False
    return keep


def greedy_gradient_removal(net, batch, line_of_edge, g_of_line, k):
    """Remove, k times, the line with the most harmful gradient."""
    keep = torch.ones_like(g_of_line, dtype=torch.bool)
    for _ in range(k):
        w = keep.float().requires_grad_(True)
        m = margin(forward_soft(net, batch, w, line_of_edge), batch.y)
        grad, = torch.autograd.grad(m.sum(), w)
        score = grad.masked_fill(~keep, float("-inf"))
        keep = keep & topk_removal(score, g_of_line, 1)
    return keep


def _project(p, g_of_line, k, iters=40):
    """Project removal weights onto 0 <= p <= 1 with sum p <= k per graph."""
    p = p.clamp(0, 1)
    G = int(g_of_line.max()) + 1
    over = scatter(p, g_of_line, 0, dim_size=G, reduce="sum") > k
    lo = torch.zeros(G, device=p.device)
    hi = scatter(p, g_of_line, 0, dim_size=G, reduce="max")
    for _ in range(iters):
        mu = (lo + hi) / 2
        s = scatter((p - mu[g_of_line]).clamp(0, 1), g_of_line, 0, dim_size=G, reduce="sum")
        lo = torch.where(s > k, mu, lo)
        hi = torch.where(s > k, hi, mu)
    mu = torch.where(over, hi, torch.zeros_like(hi))
    return (p - mu[g_of_line]).clamp(0, 1)


def pgd_removal(net, batch, line_of_edge, g_of_line, k, steps=100, lr=0.5, n_samples=20, seed=0):
    """Relaxed PGD on line weights, then sample the best k-line removal."""
    G = int(g_of_line.max()) + 1
    p = torch.full_like(g_of_line, 1e-3, dtype=torch.float)
    for t in range(steps):
        p.requires_grad_(True)
        m = margin(forward_soft(net, batch, 1 - p, line_of_edge), batch.y)
        grad, = torch.autograd.grad(m.sum(), p)
        with torch.no_grad():
            scale = scatter(grad.abs(), g_of_line, 0, dim_size=G, reduce="max")[g_of_line] + 1e-12
            p = _project(p - lr / (1 + t) ** 0.5 * grad / scale, g_of_line, k)
    p = p.detach()

    with torch.no_grad():
        best_keep = topk_removal(p, g_of_line, k)
        best_m = margin(predict(net, batch, best_keep, line_of_edge), batch.y)
        gen = torch.Generator(device=p.device).manual_seed(seed)
        for _ in range(n_samples):
            draw = torch.bernoulli(p, generator=gen)
            keep = topk_removal(torch.where(draw.bool(), p, -1.0), g_of_line, k) | ~draw.bool()
            m = margin(predict(net, batch, keep, line_of_edge), batch.y)
            better = (m < best_m)[g_of_line]
            best_keep = torch.where(better, keep, best_keep)
            best_m = torch.minimum(m, best_m)
    return best_keep
