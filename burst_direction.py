#!/usr/bin/env python3
"""Which class starts faster? Arrival times by class and the curves for Figure 1.

    python burst_direction.py --dataset gossipcop
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cascades as cs  # noqa: E402

GRID_MIN = np.unique(np.r_[0, np.logspace(-1, np.log10(60 * 24 * 30), 60)])


def stats(c):
    r = (c['t'] - c['t'][0]) / 60.0
    return dict(min_to_5=r[4], min_to_10=r[9], share_1h=float((r <= 60).mean()))


def med_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = [np.median(rng.choice(x, len(x))) for _ in range(n)]
    return [float(np.median(x)), float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def curves(C):
    out = {}
    for lab in (0, 1):
        M = []
        for c in C:
            if c['label'] != lab:
                continue
            r = (c['t'] - c['t'][0]) / 60.0
            M.append(np.searchsorted(r, GRID_MIN, 'right') / len(r))
        M = np.array(M)
        out[lab] = {q: np.quantile(M, q, 0).tolist() for q in (.25, .5, .75)}
        out[lab]['mean'] = M.mean(0).tolist()
    return out


def run(C, name, window=None):
    if window:
        C = [c for c in C if window[0] <= c['date'] <= window[1]]
    C = [c for c in C if len(c['t']) >= 10]
    y = np.array([c['label'] for c in C])
    S = [stats(c) for c in C]
    size = np.array([len(c['t']) for c in C], float)
    q = np.digitize(size, np.quantile(size, [.2, .4, .6, .8]))
    res = dict(dataset=name, n=len(C), n_fake=int(y.sum()), overall={}, by_size={})
    for k in ('min_to_5', 'min_to_10', 'share_1h'):
        x = np.array([s[k] for s in S])
        sign = 1 if k.startswith('min') else -1
        res['overall'][k] = dict(real=med_ci(x[y == 0]), fake=med_ci(x[y == 1]),
                                 auc_fake_slower=float(roc_auc_score(y, sign * x)))
        res['by_size'][k] = []
        for g in range(5):
            m = q == g
            if min((y[m] == 0).sum(), (y[m] == 1).sum()) < 10:
                continue
            res['by_size'][k].append(dict(quintile=g, size_range=[float(size[m].min()), float(size[m].max())],
                                          n_real=int((y[m] == 0).sum()), n_fake=int((y[m] == 1).sum()),
                                          real=float(np.median(x[m & (y == 0)])),
                                          fake=float(np.median(x[m & (y == 1)])),
                                          auc_fake_slower=float(roc_auc_score(y[m], sign * x[m]))))
    res['curves'] = dict(grid_min=GRID_MIN.tolist(), **{str(k): v for k, v in curves(C).items()})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='gossipcop')
    ap.add_argument('--window', default=None, help='days since 1970, lo,hi')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    C = cs.load_gossipcop() if a.dataset == 'gossipcop' else cs.load_weibo()
    w = tuple(map(float, a.window.split(','))) if a.window else None
    r = run(C, a.dataset, w)
    r['window'] = w
    print(f'{a.dataset}: {r["n"]} cascades with >= 10 reshares ({r["n_fake"]} fake)')
    for k, v in r['overall'].items():
        print(f'  {k:10s} real {v["real"][0]:8.2f} [{v["real"][1]:.2f},{v["real"][2]:.2f}]  '
              f'fake {v["fake"][0]:8.2f} [{v["fake"][1]:.2f},{v["fake"][2]:.2f}]  AUC(fake slower) {v["auc_fake_slower"]:.3f}')
        for g in r['by_size'][k]:
            print(f'      size {g["size_range"][0]:.0f}-{g["size_range"][1]:.0f}: real {g["real"]:.2f} fake {g["fake"]:.2f} '
                  f'AUC {g["auc_fake_slower"]:.3f} (n {g["n_real"]}/{g["n_fake"]})')
    out = a.out or f'results/burst_direction_{a.dataset}{"_window" if w else ""}.json'
    json.dump(r, open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
