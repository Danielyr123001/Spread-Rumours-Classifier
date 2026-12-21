#!/usr/bin/env python3
"""The same attacks on GNNs.

Bi-GCN and a two-layer GCN (encoder without text or user features),
and HierCas and CasDacGCN from cascade_models.py. Nodes carry only structure,
plus the reshare time in the -time variants.

    python gnn_redteam.py
    python gnn_redteam.py --archs HierCas,CasDacGCN --views whole,1h,first10 \
        --draws 5 --seeds 0 --aware_time_only --out results/redteam_gnn_cascade.json
"""
import argparse, json, sys, time, warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GCNConv, global_mean_pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascades import apply_view, load_gossipcop  # noqa: E402
from cascade_models import CasDacGCN, HierCas, to_graph_pkg  # noqa: E402
from redteam import BUDGETS, FRACS, Mimic, adaptive, evaluate, naive  # noqa: E402

warnings.filterwarnings('ignore')
torch.set_num_threads(2)
VIEWS = {'whole': 'whole', '1h': 'h:1', 'first10': 'k:10'}


def to_graph(c, use_time):
    m = len(c['t']); n = m + 1
    par = np.r_[-1, np.where(c['parent'] < 0, 0, c['parent'] + 1)]
    depth = np.zeros(n); outdeg = np.zeros(n); sub = np.ones(n)
    for v in range(1, n):
        depth[v] = depth[par[v]] + 1; outdeg[par[v]] += 1
    for v in range(n - 1, 0, -1):
        sub[par[v]] += sub[v]
    cols = [np.log1p(outdeg), np.log1p(depth), sub / n]
    if use_time:
        cols.append(np.r_[0.0, np.log1p((c['t'] - c['t'][0]) / 60.0)])
    root = np.zeros(n); root[0] = 1.0
    cols.append(root)
    x = torch.tensor(np.stack(cols, 1), dtype=torch.float)
    src = torch.tensor(par[1:], dtype=torch.long); dst = torch.arange(1, n)
    return Data(x=x, edge_index=torch.stack([src, dst]), num_nodes=n)


class BiGCN(nn.Module):
    # Bian et al. 2020, top-down and bottom-up branches with root enhancement

    def __init__(self, d_in, hidden=128, dropout=0.3):
        super().__init__()
        self.td = nn.ModuleList([GCNConv(d_in, hidden), GCNConv(hidden, hidden)])
        self.bu = nn.ModuleList([GCNConv(d_in, hidden), GCNConv(hidden, hidden)])
        self.rp_td, self.rp_bu = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.cls = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.drop = nn.Dropout(dropout)

    def branch(self, x, ei, convs, rp, batch, roots):
        for i, conv in enumerate(convs):
            x = self.drop(F.relu(conv(x, ei)))
            if i == 0:
                x = x + rp(x[roots][batch])
        return x

    def forward(self, b):
        roots = b.ptr[:-1]
        td = self.branch(b.x, b.edge_index, self.td, self.rp_td, b.batch, roots)
        bu = self.branch(b.x, b.edge_index.flip(0), self.bu, self.rp_bu, b.batch, roots)
        h = torch.cat([global_mean_pool(td, b.batch), global_mean_pool(bu, b.batch)], 1)
        return self.cls(self.drop(h)).squeeze(-1)


class GCN(nn.Module):
    def __init__(self, d_in, hidden=128, dropout=0.3):
        super().__init__()
        self.c1, self.c2 = GCNConv(d_in, hidden), GCNConv(hidden, hidden)
        self.cls = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.drop = nn.Dropout(dropout)

    def forward(self, b):
        ei = torch.cat([b.edge_index, b.edge_index.flip(0)], 1)
        x = self.drop(F.relu(self.c1(b.x, ei)))
        x = self.drop(F.relu(self.c2(x, ei)))
        return self.cls(global_mean_pool(x, b.batch)).squeeze(-1)


def collate(gs):
    return Batch.from_data_list(gs)


class GNNDetector:
    def __init__(self, arch, use_time, view, seed, epochs=60, patience=15, warmup=10, lr=1e-3, bs=32):
        if arch in ('HierCas', 'CasDacGCN'):  # slower, shorter schedule
            epochs, patience = 40, 10
        self.arch, self.use_time, self.view, self.seed = arch, use_time, view, seed
        self.epochs, self.patience, self.warmup, self.lr, self.bs = epochs, patience, warmup, lr, bs
        self.kind = 'GNN'

    def graphs(self, cs):
        f = to_graph_pkg if self.arch in ('HierCas', 'CasDacGCN') else to_graph
        return [f(apply_view(c, self.view, strict=False), self.use_time) for c in cs]

    def fit(self, cs, y, val_frac=0.1):
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        G = self.graphs(cs); y = np.asarray(y)
        o = np.argsort([c['date'] for c in cs], kind='stable'); cut = int((1 - val_frac) * len(o))
        tr, va = o[:cut], o[cut:]
        d_in = G[0].x.shape[1]
        if self.arch in ('HierCas', 'CasDacGCN'):
            self.m = {'HierCas': HierCas, 'CasDacGCN': CasDacGCN}[self.arch](in_dim=d_in, hidden=128, dropout=0.3)
        else:
            self.m = (BiGCN if self.arch == 'BiGCN' else GCN)(d_in)
        opt = torch.optim.Adam(self.m.parameters(), lr=self.lr, weight_decay=1e-4)
        pw = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float)
        Gva = collate([G[i] for i in va]); best, best_state, bad = -1, None, 0
        for ep in range(self.epochs):
            self.m.train()
            perm = tr[rng.permutation(len(tr))]
            for s in range(0, len(tr), self.bs):
                idx = perm[s:s + self.bs]
                b = collate([G[i] for i in idx])
                loss = F.binary_cross_entropy_with_logits(self.m(b), torch.tensor(y[idx], dtype=torch.float), pos_weight=pw)
                opt.zero_grad(); loss.backward(); opt.step()
            self.m.eval()
            with torch.no_grad():
                auc = roc_auc_score(y[va], self.m(Gva).numpy())
            if auc > best:
                best, bad = auc, 0
                best_state = {k: v.clone() for k, v in self.m.state_dict().items()}
            elif ep >= self.warmup:
                bad += 1
                if bad >= self.patience:
                    break
        self.m.load_state_dict(best_state); self.m.eval(); self.val_auc = best; self.epochs_run = ep + 1
        return self

    def score(self, cs, chunk=512):
        G = self.graphs(cs); out = []
        with torch.no_grad():
            for s in range(0, len(G), chunk):
                out.append(self.m(collate(G[s:s + chunk])).numpy())
        return np.concatenate(out)

    def contributions(self, cs):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--draws', type=int, default=10)
    ap.add_argument('--views', default='whole,1h,first10')
    ap.add_argument('--archs', default='BiGCN,GCN')
    ap.add_argument('--out', default='results/redteam_gnn.json')
    ap.add_argument('--time_variants', default='1,0')
    ap.add_argument('--aware_time_only', action='store_true',
                    help='skip the detector-aware attack for models without time (bot timing cannot matter to them)')
    a = ap.parse_args()
    C = load_gossipcop(upfd_raw='data/upfd/gossipcop/raw', min_n=10)
    y = np.array([c['label'] for c in C])
    o = np.argsort([c['date'] for c in C], kind='stable'); cut = int(.7 * len(o))
    tr, te = o[:cut], o[cut:]
    Ctr = [C[i] for i in tr]; ytr = y[tr]
    fake = [C[i] for i in te if y[i] == 1]; real = [C[i] for i in te if y[i] == 0]
    mimic = Mimic([c for c, l in zip(Ctr, ytr) if l == 0])
    res = dict(n=len(C), n_train=len(tr), n_test=len(te), n_fake_test=len(fake), draws=a.draws,
               seeds=[int(s) for s in a.seeds.split(',')], results={})
    if Path(a.out).exists():
        res = json.load(open(a.out))
    for vname in a.views.split(','):
        for arch in a.archs.split(','):
            for use_time in [bool(int(v)) for v in a.time_variants.split(',')]:
                key = f'{vname}/{arch}{"-time" if use_time else ""}'
                if key in res['results']:
                    continue
                t0 = time.time(); per_seed = []
                for seed in res['seeds']:
                    det = GNNDetector(arch, use_time, VIEWS[vname], seed).fit(Ctr, ytr)
                    s_real, s_fake = det.score(real), det.score(fake)
                    thr = float(np.quantile(s_real, 0.9))
                    yy = np.r_[np.ones(len(fake)), np.zeros(len(real))]
                    r = dict(clean_auc=float(roc_auc_score(yy, np.r_[s_fake, s_real])),
                             clean_tpr10=float((s_fake > thr).mean()), val_auc=float(det.val_auc),
                             epochs=det.epochs_run, attacks={})
                    rng = np.random.default_rng(seed)
                    r['attacks']['naive-10m'] = evaluate(det, fake, real, thr, lambda g, b: naive(g, b, 600), BUDGETS, a.draws, 'root', rng)
                    r['attacks']['naive-10m-chain'] = evaluate(det, fake, real, thr, lambda g, b: naive(g, b, 600), BUDGETS, a.draws, 'chain', rng)
                    r['attacks']['mimicry'] = evaluate(det, fake, real, thr, mimic, BUDGETS, a.draws, 'root', rng)
                    r['attacks']['naive-10m-frac'] = evaluate(det, fake, real, thr, lambda g, b: naive(g, b, 600), FRACS, a.draws, 'root', rng, frac=True)
                    if use_time or not a.aware_time_only:
                        G = [adaptive(det, c, BUDGETS, 'root', 0) for c in fake]
                        r['attacks']['adaptive'] = {str(b): dict(tpr10=float(np.mean([g[b] > thr for g in G]))) for b in BUDGETS}
                    per_seed.append(r)
                m = dict(clean_auc=float(np.mean([r['clean_auc'] for r in per_seed])),
                         clean_auc_sd=float(np.std([r['clean_auc'] for r in per_seed])),
                         clean_tpr10=float(np.mean([r['clean_tpr10'] for r in per_seed])), attacks={}, per_seed=per_seed)
                for att in per_seed[0]['attacks']:
                    m['attacks'][att] = {}
                    for b in per_seed[0]['attacks'][att]:
                        vals = [r['attacks'][att][b] for r in per_seed]
                        e = dict(tpr10=float(np.mean([v['tpr10'] for v in vals])),
                                 tpr10_seed_sd=float(np.std([v['tpr10'] for v in vals])))
                        if 'fa_real' in vals[0]:
                            e['fa_real'] = float(np.mean([v['fa_real'] for v in vals]))
                            e['tpr10_sd'] = float(np.mean([v['tpr10_sd'] for v in vals]))
                        m['attacks'][att][b] = e
                res['results'][key] = m
                m['draws'] = a.draws
                tl = lambda k: ' '.join(f'{v["tpr10"]:.2f}' for v in m['attacks'][k].values()) if k in m['attacks'] else '-'
                print(f'[{key:22s}] clean AUC {m["clean_auc"]:.3f}±{m["clean_auc_sd"]:.3f} tpr10 {m["clean_tpr10"]:.2f} | '
                      f'naive {tl("naive-10m")} | chain {tl("naive-10m-chain")} | mimic {tl("mimicry")} | '
                      f'aware {tl("adaptive")} | ({time.time() - t0:.0f}s)', flush=True)
                json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
