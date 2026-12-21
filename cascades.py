#!/usr/bin/env python3
"""Load GossipCop and Weibo cascades and cut them to a view.

A cascade is a dict with label (1 = fake/rumour), t (sorted reshare times in
seconds), parent (index of the parent reshare, -1 for the source, or None),
date (days, used for splits and audits only) and id.
"""
import csv, pickle, sys
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)
ROOT = Path(__file__).resolve().parent
(ROOT / 'results').mkdir(exist_ok=True)


def load_gossipcop(fnn_dir=ROOT / 'data/fakenewsnet', meta_dir=ROOT / 'data/upfd_meta',
                   upfd_raw=None, min_n=2, name='gossipcop'):
    """Times from the UPFD mapping pickles, labels from FakeNewsNet.
    With upfd_raw, parents are added from the UPFD edge list."""
    idm = pickle.load(open(Path(meta_dir, f'{name[:3]}_id_twitter_mapping.pkl'), 'rb'))
    tm = pickle.load(open(Path(meta_dir, f'{name[:3]}_id_time_mapping.pkl'), 'rb'))
    lab = {}
    for l in ('fake', 'real'):
        for r in csv.DictReader(open(Path(fnn_dir, f'{name}_{l}.csv'), encoding='utf-8')):
            lab[r['id']] = int(l == 'fake')
    roots = [k for k in sorted(idm) if str(idm[k]).startswith(name)] + [max(idm) + 1]
    par_global = None
    if upfd_raw is not None:
        par_global, glab = _upfd_parents(Path(upfd_raw), roots)
    out = []
    for gi, (a, b) in enumerate(zip(roots[:-1], roots[1:])):
        if idm[a] not in lab:
            continue
        nodes = [k for k in range(a + 1, b) if tm.get(k) not in ('', None)]
        if len(nodes) < min_n:
            continue
        ts = np.array([tm[k] for k in nodes], float)
        o = np.argsort(ts, kind='stable')
        nodes = [nodes[i] for i in o]; ts = ts[o]
        c = dict(label=lab[idm[a]], t=ts, parent=None, date=ts[0] / 86400.0, id=idm[a])
        if par_global is not None:
            if glab[gi] != c['label']:
                raise ValueError(f'label mismatch for graph {gi} ({idm[a]})')
            pos = {k: i for i, k in enumerate(nodes)}
            p = []
            for k in nodes:
                q = par_global.get(k, a)
                while q != a and q not in pos:      # parent without a time: climb
                    q = par_global.get(q, a)
                p.append(-1 if q == a else pos[q])
            p = np.array(p)
            # a parent must come before its child in time order; ties can break it
            bad = p >= np.arange(len(p))
            p[bad] = -1
            c['parent'] = p; c['n_parent_fixed'] = int(bad.sum())
        out.append(c)
    return out


def _upfd_parents(raw, roots):
    A = np.loadtxt(raw / 'A.txt', delimiter=',', dtype=np.int64)
    gid = np.load(raw / 'node_graph_id.npy'); glab = np.load(raw / 'graph_labels.npy')
    if A.min() == 1:            # 1-based edge list
        A = A - 1
    if len(glab) != len(roots) - 1:
        raise ValueError(f'{len(glab)} graphs in UPFD, {len(roots) - 1} roots in the mapping')
    starts = np.array(roots[:-1])
    if not np.all(gid[starts] == np.arange(len(starts))):
        raise ValueError('node order of UPFD and the mapping pickles disagree')
    par = {}
    for s, d in A:
        if s == d:
            continue
        # UPFD edges point root/parent -> child; keep the first parent seen
        lo, hi = (s, d) if s < d else (d, s)
        par.setdefault(int(hi), int(lo))
    return par, glab.astype(int)


def apply_view(c, view, strict=False):
    """k:<n> keeps the first n reshares (None if fewer), h:<x> the first x hours.
    An h-view always keeps the first reshare, so slow stories are not dropped."""
    t, p = c['t'], c['parent']
    if view == 'whole':
        keep = len(t)
    elif view.startswith('k:'):
        k = int(view[2:])
        if len(t) < k:
            return None
        keep = k
    elif view.startswith('h:'):
        keep = int(np.searchsorted(t - t[0], float(view[2:]) * 3600, 'right'))
        if keep < 2 and strict:
            return None
        keep = max(keep, 1)
    else:
        raise ValueError(view)
    d = dict(c); d['t'] = t[:keep]
    d['parent'] = None if p is None else p[:keep]
    return d


VIEWS = ['whole', 'k:5', 'k:10', 'k:20', 'k:50', 'h:1', 'h:6', 'h:24']


def load_weibo(path=ROOT / 'data/weibo_timed/weibo_cascades.pkl',
               label_file=ROOT / 'data/weibo/weibo_id_label.txt', min_n=2, stats=None):
    """Weibo events from weibo_extract.py. Unlabelled events are dropped and a
    reshare with a missing or later parent is attached to the source."""
    E = pickle.load(open(path, 'rb'))
    lab = {}
    for line in open(label_file):
        a = line.split()
        if len(a) >= 2:
            lab[a[0]] = int(a[1])
    st = dict(events=len(E), unlabelled=0, missing_parent=0, parent_not_earlier=0, too_small=0)
    out = []
    for eid in sorted(E):
        if eid not in lab:
            st['unlabelled'] += 1; continue
        P = E[eid]
        src = [p for p in P if p[1] is None][0][0]
        R = [p for p in P if p[1] is not None]
        if len(R) < min_n:
            st['too_small'] += 1; continue
        R.sort(key=lambda p: p[2])
        pos = {m: i for i, (m, _, _) in enumerate(R)}
        par = []
        for i, (m, q, t) in enumerate(R):
            if q == src:
                par.append(-1)
            elif q not in pos:
                st['missing_parent'] += 1; par.append(-1)
            elif pos[q] >= i:
                st['parent_not_earlier'] += 1; par.append(-1)
            else:
                par.append(pos[q])
        t = np.array([p[2] for p in R], float)
        out.append(dict(label=lab[eid], t=t, parent=np.array(par), date=t[0] / 86400.0, id=eid))
    if stats is not None:
        stats.update(st)
    return out
