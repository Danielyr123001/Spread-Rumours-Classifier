#!/usr/bin/env python3
"""Fingerprint and reference detectors on unmodified data.

    python fp_eval.py --dataset gossipcop --upfd_raw data/upfd/gossipcop/raw
    python fp_eval.py --dataset weibo --window 2010-12-01,2014-04-30
"""
import argparse, json, sys, time, warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascades import VIEWS, apply_view, load_gossipcop  # noqa: E402
from fingerprint import Fingerprint, featurise  # noqa: E402

warnings.filterwarnings('ignore')


def adj_auc(y, s, strata):
    # covariate-adjusted AUC (Janes and Pepe): positives ranked among negatives of their stratum
    pv = []
    for g in np.unique(strata):
        m = strata == g
        neg = np.sort(s[m & (y == 0)])
        if len(neg) == 0 or (m & (y == 1)).sum() == 0:
            continue
        for v in s[m & (y == 1)]:
            pv.append((np.searchsorted(neg, v, 'left') + np.searchsorted(neg, v, 'right')) / 2 / len(neg))
    return float(np.mean(pv))


def gbt():
    return HistGradientBoostingClassifier(max_depth=3, random_state=0)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))


def boot_ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    a = []
    for _ in range(n):
        b = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        a.append(roc_auc_score(y[b], s[b]))
    return [float(np.quantile(a, .025)), float(np.quantile(a, .975))]


def tpr_at(y, s, fpr=0.1):
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float((s[y == 1] > thr).mean())


def fit_scores(F, parts, y, tr, te, meta):
    out = {}
    X = np.hstack([F[p] for p in parts])
    fp = Fingerprint(parts).fit({p: F[p][tr] for p in parts}, y[tr])
    Fte = {p: F[p][te] for p in parts}
    out['FP'] = fp.score(Fte)
    for p, c in fp.contributions(Fte).items():
        out[f'FPc-{p}'] = c
    for p in parts:
        out[f'FP-{p}'] = Fingerprint([p]).fit({p: F[p][tr]}, y[tr]).score({p: F[p][te]})
        out[f'GBT-{p}'] = gbt().fit(F[p][tr], y[tr]).predict_proba(F[p][te])[:, 1]
    out['GBT'] = gbt().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    out['LR'] = lr().fit(X[tr], y[tr]).decision_function(X[te])
    out['meta'] = gbt().fit(meta[tr], y[tr]).predict_proba(meta[te])[:, 1]
    MX = np.c_[meta, X]
    out['meta+all'] = gbt().fit(MX[tr], y[tr]).predict_proba(MX[te])[:, 1]
    return out


def summarise(y, S, size, month, ci=True):
    q = np.digitize(size, np.quantile(size, [.2, .4, .6, .8]))
    res = {'n': int(len(y)), 'n_fake': int(y.sum())}
    for k, s in S.items():
        r = dict(auc=float(roc_auc_score(y, s)), tpr10=tpr_at(y, s))
        if k in ('FP', 'GBT', 'LR') or k.startswith('FP-') or k.startswith('GBT-'):
            r['aauc_size'] = adj_auc(y, s, q); r['aauc_date'] = adj_auc(y, s, month)
            if ci:
                r['auc_ci'] = boot_ci(y, s)
        res[k] = r
    res['d_auc'] = res['meta+all']['auc'] - res['meta']['auc']
    return res


def run_view(C, view, parts, protocols):
    Cv = [apply_view(c, view) for c in C]
    keep = np.array([c is not None for c in Cv])
    Cv = [c for c in Cv if c is not None]
    C0 = [c for c, k in zip(C, keep) if k]
    y = np.array([c['label'] for c in Cv])
    date = np.array([c['date'] for c in C0])
    size = np.array([len(c['t']) for c in C0], float)  # final size
    month = np.floor(date / 30.44).astype(int)
    meta = np.c_[np.log(size), date]
    F = featurise(Cv, parts)
    out = {}
    for proto in protocols:
        if proto.startswith('chrono'):
            frac = float(proto.split('-')[1])
            o = np.argsort(date, kind='stable'); cut = int(frac * len(o))
            splits = [(o[:cut], o[cut:])]
        else:
            splits = list(StratifiedKFold(5, shuffle=True, random_state=0).split(meta, y))
        S, te_all = {}, []
        for tr, te in splits:
            s = fit_scores(F, parts, y, tr, te, meta)
            for k, v in s.items():
                S.setdefault(k, []).append(v)
            te_all.append(te)
        te = np.concatenate(te_all)
        S = {k: np.concatenate(v) for k, v in S.items()}
        r = summarise(y[te], S, size[te], month[te])
        if proto.startswith('chrono'):
            r['train_end_date'] = float(date[splits[0][0]].max())
        out[proto] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='gossipcop')
    ap.add_argument('--upfd_raw', default=None)
    ap.add_argument('--views', default=','.join(VIEWS))
    ap.add_argument('--protocols', default='chrono-0.6,chrono-0.7,chrono-0.8,random')
    ap.add_argument('--out', default=None)
    ap.add_argument('--window', default=None, help='keep stories first reshared in [lo, hi] (YYYY-MM-DD,YYYY-MM-DD)')
    ap.add_argument('--update', action='store_true',
                    help='recompute only the views given in --views and keep the other views of an existing result file')
    a = ap.parse_args()
    if a.dataset == 'gossipcop':
        C = load_gossipcop(upfd_raw=a.upfd_raw)
    else:
        from cascades import load_weibo
        C = load_weibo()
    if a.window:
        from datetime import datetime, timezone
        lo, hi = [datetime.strptime(x, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp() / 86400 for x in a.window.split(',')]
        C = [c for c in C if lo <= c['date'] <= hi]
    parts = ['context', 'burst'] + (['branch'] if C[0]['parent'] is not None else [])
    print(f'{a.dataset}: {len(C)} cascades ({sum(c["label"] for c in C)} fake); parts {parts}')
    res = {'dataset': a.dataset, 'parts': parts, 'n_cascades': len(C), 'n_fake': int(sum(c['label'] for c in C)),
           'window': a.window, 'views': {}}
    for v in a.views.split(','):
        t0 = time.time()
        res['views'][v] = run_view(C, v, parts, a.protocols.split(','))
        r = res['views'][v]
        for p, x in r.items():
            print(f'  {v:6s} {p:10s} n={x["n"]:5d}  FP {x["FP"]["auc"]:.3f} [{x["FP"]["auc_ci"][0]:.3f},{x["FP"]["auc_ci"][1]:.3f}]  '
                  f'GBT {x["GBT"]["auc"]:.3f}  LR {x["LR"]["auc"]:.3f}  ' +
                  '  '.join(f'GBT-{q} {x["GBT-" + q]["auc"]:.3f}' for q in parts) +
                  f'  meta {x["meta"]["auc"]:.3f}  dAUC {x["d_auc"]:+.3f}  '
                  f'FP tpr10 {x["FP"]["tpr10"]:.2f} GBT tpr10 {x["GBT"]["tpr10"]:.2f}')
        print(f'    ({time.time() - t0:.0f}s)', flush=True)
    out = a.out or f'results/fp_eval_{a.dataset}{"_tree" if "branch" in parts else ""}{"_window" if a.window else ""}.json'
    if a.update and Path(out).exists():
        old = json.load(open(out))
        same = all(old.get(k) == res[k] for k in ('dataset', 'parts', 'n_cascades', 'window'))
        if not same:
            raise SystemExit(f'--update: {out} was computed on different data; rerun without --update')
        old['views'].update(res['views'])
        res['views'] = {v: old['views'][v] for v in VIEWS if v in old['views']}
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
