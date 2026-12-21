#!/usr/bin/env python3
"""Run from the repository root: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cascades import apply_view                         # noqa: E402
from fingerprint import Fingerprint, branch_feats, burst_feats, featurise  # noqa: E402
from redteam import add_reshares                        # noqa: E402


def random_cascade(rng, n=None, label=0):
    n = n or int(rng.integers(10, 80))
    t = np.sort(rng.exponential(600, n)).cumsum() / 10
    parent = np.array([-1 if i == 0 else int(rng.integers(-1, i)) for i in range(n)])
    return dict(label=label, t=t, parent=parent, date=float(rng.uniform(17000, 17500)), id=str(rng.integers(1e9)))


def toy_dataset(seed=0, n=200):
    # fake stories start slower here
    rng = np.random.default_rng(seed)
    C = []
    for i in range(n):
        c = random_cascade(rng, label=i % 2)
        if c['label'] == 1:
            c['t'] = c['t'][0] + (c['t'] - c['t'][0]) * 5
        C.append(c)
    return C


def test_branch_feats_small_tree():
    # source -> a -> b, source -> c
    f = dict(zip(['resharer_share', 'mean_branching', 'root_child_share', 'depth1', 'depth2', 'depth3', 'depth4',
                  'depth5plus', 'mean_depth', 'max_depth', 'structural_virality'], branch_feats(np.array([-1, 0, -1]))))
    assert np.isclose(f['root_child_share'], 2 / 3) and np.isclose(f['depth2'], 1 / 3)
    assert f['max_depth'] == 2 and np.isclose(f['mean_depth'], 4 / 3)


def test_burst_feats_ignore_absolute_time():
    """burst features use times relative to the first reshare only"""
    c = random_cascade(np.random.default_rng(2))
    assert np.allclose(burst_feats(c['t']), burst_feats(c['t'] + 1e6))


def test_views():
    c = random_cascade(np.random.default_rng(3), n=30)
    v = apply_view(c, 'k:5')
    assert len(v['t']) == 5 and len(v['parent']) == 5
    assert apply_view(c, 'k:50') is None
    v = apply_view(c, 'h:1')
    assert v is not None and (v['t'] - v['t'][0]).max() <= 3600
    assert len(apply_view(c, 'whole')['t']) == 30
    # a slow story is kept with its first reshare only
    slow = dict(label=1, date=0.0, id='slow', t=np.array([0.0, 7200.0, 9000.0]), parent=np.array([-1, 0, 0]))
    v = apply_view(slow, 'h:1')
    assert v is not None and len(v['t']) == 1 and len(v['parent']) == 1
    F = featurise([v])
    assert all(np.isfinite(x).all() for x in F.values())
    for k in (3, 7, 12):
        p = apply_view(c, f'k:{k}')['parent']
        assert (p < np.arange(k)).all()


def test_fingerprint_split_is_exact_and_linear():
    C = toy_dataset()
    y = np.array([c['label'] for c in C])
    F = featurise(C)
    fp = Fingerprint(['context', 'burst', 'branch']).fit(F, y)
    con = fp.contributions(F)
    assert np.allclose(sum(con.values()), fp.score(F))
    a = 0.3
    Fa = {p: F[p][:1] for p in F}; Fb = {p: F[p][1:2] for p in F}
    Fm = {p: a * Fa[p] + (1 - a) * Fb[p] for p in F}
    ca, cb, cm = fp.contributions(Fa), fp.contributions(Fb), fp.contributions(Fm)
    for p in F:
        assert np.allclose(cm[p], a * ca[p] + (1 - a) * cb[p])
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, fp.score(F)) > 0.8
    assert fp.nearest(Fa, k=3).shape == (1, 3)


def test_add_reshares_bookkeeping():
    c = random_cascade(np.random.default_rng(4), n=20)
    offs = [5.0, 30.0, 120.0]
    for tree in ('root', 'chain'):
        d = add_reshares(c, offs, tree)
        assert len(d['t']) == 23 and np.all(np.diff(d['t']) >= 0)
        assert (d['parent'] < np.arange(23)).all()
        assert len(c['t']) == 20
    d = add_reshares(c, offs, 'root')
    bots = np.isin(d['t'], c['t'][0] + np.array(offs))
    assert (d['parent'][bots] == -1).all()
    d = add_reshares(c, offs, 'chain')
    bot_idx = np.where(np.isin(d['t'], c['t'][0] + np.array(offs)))[0]
    assert d['parent'][bot_idx[0]] == -1 and list(d['parent'][bot_idx[1:]]) == list(bot_idx[:-1])
    assert add_reshares(c, [], 'root') is c


def test_graph_builders():
    from cascade_models import to_graph_pkg
    from gnn_redteam import collate, to_graph
    c = random_cascade(np.random.default_rng(5), n=12)
    for use_time, d in ((True, 5), (False, 4)):
        g = to_graph(c, use_time)
        assert g.num_nodes == 13 and g.x.shape == (13, d) and g.edge_index.shape == (2, 12)
        h = to_graph_pkg(c, use_time)
        assert int(h.n_real) == 13 and h.x.shape[1] == d
        if not use_time:
            assert float(h.t_norm.abs().sum()) == 0.0
    b = collate([to_graph(c, True), to_graph(c, True)])
    assert b.edge_index.max() == 25


if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_')]
    for t in tests:
        t(); print('ok  ', t.__name__)
    print(f'{len(tests)} tests run')
