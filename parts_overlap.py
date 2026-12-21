#!/usr/bin/env python3
"""Do the burst and branch parts make the same mistakes? (GossipCop, chronological split)"""
import json, sys, warnings
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascades import apply_view, load_gossipcop  # noqa: E402
from fingerprint import featurise  # noqa: E402

warnings.filterwarnings('ignore')


def gbt():
    return HistGradientBoostingClassifier(max_depth=3, random_state=0)


def main():
    C = load_gossipcop(upfd_raw='data/upfd/gossipcop/raw')
    res = {}
    for view in ('whole', 'k:10', 'k:50', 'h:1', 'h:24'):
        Cv = [apply_view(c, view) for c in C]
        C0 = [c for c, v in zip(C, Cv) if v is not None]; Cv = [v for v in Cv if v is not None]
        y = np.array([c['label'] for c in Cv]); date = np.array([c['date'] for c in C0])
        o = np.argsort(date, kind='stable'); cut = int(.7 * len(o)); tr, te = o[:cut], o[cut:]
        F = featurise(Cv, ['burst', 'branch'])
        p = {k: gbt().fit(F[k][tr], y[tr]).predict_proba(F[k][te])[:, 1] for k in ('burst', 'branch')}
        X = np.hstack([F['burst'], F['branch']])
        both = gbt().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        yt = y[te]
        err = {k: np.where(yt == 1, 1 - v, v) for k, v in p.items()}
        dec = {k: v > np.quantile(v[yt == 0], .9) for k, v in p.items()}
        ok = {k: d == (yt == 1) for k, d in dec.items()}
        b01 = int((ok['burst'] & ~ok['branch']).sum()); b10 = int((~ok['burst'] & ok['branch']).sum())
        r = dict(n=int(len(yt)),
                 auc_burst=float(roc_auc_score(yt, p['burst'])), auc_branch=float(roc_auc_score(yt, p['branch'])),
                 auc_both=float(roc_auc_score(yt, both)),
                 auc_mean=float(roc_auc_score(yt, (p['burst'] + p['branch']) / 2)),
                 err_spearman=float(spearmanr(err['burst'], err['branch'])[0]),
                 only_burst_right=b01, only_branch_right=b10,
                 both_wrong=int((~ok['burst'] & ~ok['branch']).sum()),
                 mcnemar_p=float(binomtest(b01, b01 + b10).pvalue) if b01 + b10 else 1.0)
        res[view] = r
        print(f'{view:6s} n={r["n"]:5d} burst {r["auc_burst"]:.3f} branch {r["auc_branch"]:.3f} both {r["auc_both"]:.3f} '
              f'mean {r["auc_mean"]:.3f} | error corr {r["err_spearman"]:.2f} | only burst right {b01}, only branch right {b10}, '
              f'both wrong {r["both_wrong"]}, McNemar p {r["mcnemar_p"]:.3g}')
    json.dump(res, open('results/parts_overlap.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
