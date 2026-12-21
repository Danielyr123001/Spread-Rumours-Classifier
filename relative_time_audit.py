#!/usr/bin/env python3
"""Does timing still separate the classes once stories are matched on size,
posting date and duration? (GossipCop, timestamps only)"""
import argparse, csv, json, pickle, sys, warnings
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
csv.field_size_limit(sys.maxsize)
K_EARLY = 10


def load(name, short, fnn_dir):
    idm = pickle.load(open(f'data/upfd_meta/{short}_id_twitter_mapping.pkl', 'rb'))
    tm = pickle.load(open(f'data/upfd_meta/{short}_id_time_mapping.pkl', 'rb'))
    lab = {}
    for l in ('fake', 'real'):
        for r in csv.DictReader(open(Path(fnn_dir, f'{name}_{l}.csv'), encoding='utf-8')):
            lab[r['id']] = int(l == 'fake')
    roots = [k for k in sorted(idm) if str(idm[k]).startswith(name)] + [max(idm) + 1]
    out = []
    for a, b in zip(roots[:-1], roots[1:]):
        ts = np.array(sorted(tm[k] for k in range(a + 1, b) if tm.get(k) not in ('', None)), float)
        if idm[a] in lab and len(ts) >= K_EARLY:
            out.append((lab[idm[a]], ts))
    return out


def feats(ts):
    r = ts - ts[0]; T = max(r[-1], 1.0); n = len(r)
    gaps = np.diff(r)
    burst = (gaps.std() - gaps.mean()) / (gaps.std() + gaps.mean() + 1e-9)
    nr = r / T
    norm = list(np.quantile(nr, [.1, .2, .3, .4, .5, .6, .7, .8, .9])) + \
        [burst, float((gaps == 0).mean())]
    absf = [np.log1p(T)] + [np.log1p(r[min(k, n) - 1]) for k in (5, 10, 20)] + \
        [float((r <= 3600).mean()), float((r <= 86400).mean())]
    e = r[:K_EARLY]; eg = np.diff(e)
    early = [np.log1p(e[-1])] + list(np.log1p(np.quantile(e, [.25, .5, .75]))) + \
        [(eg.std() - eg.mean()) / (eg.std() + eg.mean() + 1e-9)]
    return dict(size=[np.log(n)], abs=absf, norm=norm, early=early,
                date=ts[0] / 86400.0, logdur=np.log1p(T), logn=np.log(n))


def pairs(y, cols, calipers):
    # optimal 1:1 matching of fake to real stories within the calipers
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    cost = np.zeros((len(i1), len(i0)))
    bad = np.zeros_like(cost, bool)
    for c, cal in zip(cols, calipers):
        d = np.abs(c[i1, None] - c[None, i0])
        cost += (d / cal) ** 2; bad |= d > cal
    cost[bad] = 1e9
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < 1e9
    a, b = i1[r[ok]], i0[c[ok]]
    idx = np.concatenate([a, b]); grp = np.concatenate([np.arange(len(a))] * 2)
    return idx, grp


def cv_auc(X, y, groups=None, model='lr'):
    m = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)) if model == 'lr'
         else HistGradientBoostingClassifier(max_depth=3, random_state=0))
    split = (GroupKFold(5).split(X, y, groups) if groups is not None
             else StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    aucs = []
    for tr, te in split:
        m.fit(X[tr], y[tr])
        s = m.decision_function(X[te]) if model == 'lr' else m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], s))
    return float(np.mean(aucs)), float(np.std(aucs))


def run(name, short, fnn_dir):
    data = load(name, short, fnn_dir)
    y = np.array([d[0] for d in data]); F = [feats(d[1]) for d in data]
    get = lambda k: np.array([f[k] for f in F], float)
    S, A, N, E = get('size'), get('abs'), get('norm'), get('early')
    date, dur, logn = get('date'), get('logdur'), get('logn')
    sets = {'size': S, 'abs': A, 'norm': N, 'early-k': E, 'abs+norm': np.hstack([A, N])}
    settings = {'all': (np.arange(len(y)), None)}
    settings['size'] = pairs(y, [logn], [0.1])
    settings['size+date'] = pairs(y, [logn, date], [0.1, 30])
    settings['size+date+dur'] = pairs(y, [logn, date, dur], [0.1, 30, 0.25])
    res = {}
    print(f'\n=== {name}: {len(y)} cascades with >= {K_EARLY} reshares ({y.sum()} fake)')
    for sname, (idx, grp) in settings.items():
        yy = y[idx]
        if min(yy.sum(), (1 - yy).sum()) < 25:
            print(f'  {sname:14s} only {len(idx)} cascades, skipped'); continue
        dauc = roc_auc_score(yy, date[idx]); dauc = max(dauc, 1 - dauc)
        line = f'  {sname:14s} n={len(idx):5d}  date->label {dauc:.3f} |'
        res[sname] = {'n': int(len(idx)), 'date_auc': dauc}
        for fn, X in sets.items():
            lr = cv_auc(X[idx], yy, grp); gb = cv_auc(X[idx], yy, grp, 'gbt')
            res[sname][fn] = {'lr': lr, 'gbt': gb}
            line += f' {fn} {lr[0]:.3f}/{gb[0]:.3f}'
        print(line)
    # does relative timing encode the posting era within one class?
    era = {}
    for c in (0, 1):
        k = y == c
        t = (date[k] > np.median(date[k])).astype(int)
        era[c] = {fn: cv_auc(X[k], t)[0] for fn, X in sets.items()}
    print('  era (above-median posting date) from timing, within class: ' +
          '; '.join(f'class {c}: ' + ', '.join(f'{fn} {v:.3f}' for fn, v in e.items())
                    for c, e in era.items()))
    res['era'] = era
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fnn_dir', default='data/fakenewsnet')
    ap.add_argument('--out', default='results/relative_time_audit.json')
    a = ap.parse_args()
    out = {'gossipcop': run('gossipcop', 'gos', a.fnn_dir)}
    json.dump(out, open(a.out, 'w'), indent=1)
    print('\n(cells: logistic regression / boosted trees AUC, pair-grouped 5-fold)')
