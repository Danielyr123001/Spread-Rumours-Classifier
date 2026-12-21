"""HierCas and CasDacGCN, adapted from cascade size prediction to classification.

Both read a tree with typed edges and one virtual node linked to every real node.
"""
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing, global_add_pool, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

# edge_attr columns: delay, reshare edge, edge to the virtual node, edge from it
RELAY, TO_VIRT, FR_VIRT = 1, 2, 3
TYPE_COLS = (RELAY, TO_VIRT, FR_VIRT)


def to_graph_pkg(c, use_time):
    m = len(c['t']); n = m + 1
    par = np.r_[-1, np.where(c['parent'] < 0, 0, c['parent'] + 1)]
    children = [[] for _ in range(n)]
    for v in range(1, n):
        children[par[v]].append(v)

    edges, depth, order = [], np.zeros(n), [0]
    q = deque([0])
    while q:
        u = q.popleft()
        for v in sorted(children[u]):
            edges.append((u, v)); depth[v] = depth[u] + 1; order.append(v); q.append(v)

    t = np.r_[0.0, (c['t'] - c['t'][0]).astype(float)]
    if use_time and t.max() > 0:
        t_rel = t / t.max()
    elif use_time:
        rank = np.empty(n); rank[sorted(range(n), key=lambda i: (t[i], i))] = np.arange(n)
        t_rel = rank / (n - 1)
    else:
        t_rel = np.zeros(n)

    outdeg = np.zeros(n)
    for u, _ in edges:
        outdeg[u] += 1
    sub = np.ones(n)
    for v in reversed(order[1:]):
        sub[par[v]] += sub[v]

    cols = [np.log1p(outdeg), np.log1p(depth), sub / n]
    if use_time:
        cols.append(t_rel)
    root = np.zeros(n); root[0] = 1.0
    cols.append(root)
    x = torch.zeros(n + 1, len(cols))
    x[:n] = torch.tensor(np.stack(cols, 1), dtype=torch.float)

    ei_rel = torch.tensor(edges, dtype=torch.long).T
    dt = torch.tensor([max(t_rel[v] - t_rel[u], 0.0) for u, v in edges], dtype=torch.float).unsqueeze(1)
    ea_rel = torch.cat([dt, torch.tensor([[1., 0., 0.]]).expand(len(edges), -1)], 1)
    ids, vids, z = torch.arange(n), torch.full((n,), n), torch.zeros(n, 1)
    ea_v = torch.cat([torch.cat([z, torch.tensor([[0., 1., 0.]]).expand(n, -1)], 1),
                      torch.cat([z, torch.tensor([[0., 0., 1.]]).expand(n, -1)], 1)])
    ei_v = torch.stack([torch.cat([ids, vids]), torch.cat([vids, ids])])
    return Data(x=x, edge_index=torch.cat([ei_rel, ei_v], 1), edge_attr=torch.cat([ea_rel, ea_v]),
                t_norm=torch.tensor(np.r_[t_rel, 0.0], dtype=torch.float),
                d_out_raw=torch.tensor(np.r_[outdeg, 0.0], dtype=torch.float),
                n_real=n, num_nodes=n + 1)


class TypedGINEConv(MessagePassing):
    # GINE layer with one edge network per edge type
    def __init__(self, in_dim, edge_dim, out_dim):
        super().__init__(aggr='add')
        self.edge_mlps = nn.ModuleList([nn.Sequential(nn.Linear(edge_dim, in_dim), nn.ReLU()) for _ in TYPE_COLS])
        self.mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
        self.eps = nn.Parameter(torch.zeros(1))
        self._x = None

    def forward(self, x, edge_index, edge_attr):
        self._x = x
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        out = torch.zeros_like(x_j)
        for mlp, col in zip(self.edge_mlps, TYPE_COLS):
            mask = edge_attr[:, col].bool()
            if mask.any():
                out[mask] = F.relu(x_j[mask] + mlp(edge_attr[mask]))
        return out

    def update(self, aggr_out):
        x, self._x = self._x, None
        return self.mlp((1 + self.eps) * x + aggr_out)


class MLP(nn.Module):
    def __init__(self, dims, dropout=0.0):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers += [nn.ReLU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def real_mask_and_batch(data):
    # the virtual node is the last node of each cascade
    batch = data.batch
    local = torch.arange(data.x.shape[0]) - data.ptr[batch]
    return local < data.n_real[batch], batch


class HierCas(nn.Module):
    # one layer per depth level, applied outward from the root, then attention over levels
    def __init__(self, in_dim=4, edge_dim=4, hidden=128, n_levels=4, dropout=0.30):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.level_convs = nn.ModuleList([TypedGINEConv(hidden, edge_dim, hidden) for _ in range(n_levels)])
        self.level_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_levels)])
        self.level_attn = nn.Linear(hidden, 1)
        self.classifier = MLP([hidden, hidden // 2, 1], dropout=dropout)
        self.n_levels = n_levels
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def batched_depth(data, real_mask, max_level):
        ei, ea = data.edge_index, data.edge_attr
        keep = ea[:, RELAY].bool() & real_mask[ei[0]] & real_mask[ei[1]]
        src, dst = ei[0][keep], ei[1][keep]
        depth = torch.full((data.x.shape[0],), -1, dtype=torch.long)
        depth[(data.x[:, -1] == 1) & real_mask] = 0
        for lvl in range(1, max_level + 1):
            front = (depth[src] == lvl - 1) & (depth[dst] < 0)
            if not front.any():
                break
            depth[dst[front]] = lvl
        return depth

    def forward(self, data):
        real_mask, batch = real_mask_and_batch(data)
        x = self.proj(data.x)
        B = int(batch.max().item()) + 1
        depth = self.batched_depth(data, real_mask, self.n_levels - 1)
        ei, ea = data.edge_index, data.edge_attr
        levels = []
        for lvl, (conv, norm) in enumerate(zip(self.level_convs, self.level_norms)):
            within = real_mask & (depth >= 0) & (depth <= lvl)
            e = within[ei[0]] & within[ei[1]]
            x = torch.where(within.unsqueeze(1), norm(x + conv(x, ei[:, e], ea[e])), x)
            exact = real_mask & (depth == lvl)
            levels.append(global_mean_pool(x[exact], batch[exact], size=B))
        stacked = torch.stack(levels, 1)
        h = (torch.softmax(self.level_attn(stacked), 1) * stacked).sum(1)
        return self.classifier(self.drop(h)).squeeze(-1)


class CasDacGCN(nn.Module):
    # GINE layers, then a structural and a temporal attention over nodes, fused
    def __init__(self, in_dim=4, edge_dim=4, hidden=128, n_layers=6, dropout=0.30):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([TypedGINEConv(hidden, edge_dim, hidden) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])
        self.struct_attn = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.temp_attn = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.classifier = MLP([hidden * 2, hidden, 1], dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, data):
        real_mask, batch = real_mask_and_batch(data)
        x = self.proj(data.x)
        for conv, norm in zip(self.convs, self.norms):
            x = norm(x + conv(x, data.edge_index, data.edge_attr))
        xr, br = x[real_mask], batch[real_mask]
        B = int(batch.max().item()) + 1
        d = data.d_out_raw[real_mask]
        dmax = d.new_zeros(B).scatter_reduce(0, br, d, reduce='amax', include_self=True)
        a_s = pyg_softmax(self.struct_attn(torch.cat([xr, (d / (dmax[br] + 1e-9)).unsqueeze(1)], 1)), br)
        a_t = pyg_softmax(self.temp_attn(torch.cat([xr, data.t_norm[real_mask].unsqueeze(1)], 1)), br)
        h = torch.cat([global_add_pool(a_s * xr, br, size=B), global_add_pool(a_t * xr, br, size=B)], 1)
        return self.classifier(self.drop(h)).squeeze(-1)
