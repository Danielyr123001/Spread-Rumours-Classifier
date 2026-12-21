#!/usr/bin/env python3
"""Size, posting date and class balance per dataset."""
import json, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cascades as cs  # noqa: E402


def a(y, s):
    v = roc_auc_score(y, s); return float(max(v, 1 - v))


def iso(d):
    return datetime.fromtimestamp(d * 86400, timezone.utc).strftime('%Y-%m')


def row(C):
    y = np.array([c['label'] for c in C]); d = np.array([c['date'] for c in C])
    n = np.array([len(c['t']) for c in C], float)
    o = np.argsort(d, kind='stable'); cut = int(.7 * len(o))
    return dict(n=int(len(y)), n_fake=int(y.sum()), n_reshares=int(n.sum()), date_auc=a(y, d), size_auc=a(y, n),
                median_date_real=iso(np.median(d[y == 0])), median_date_fake=iso(np.median(d[y == 1])),
                fake_share_old70=float(y[o[:cut]].mean()), fake_share_new30=float(y[o[cut:]].mean()))


def main():
    res = {'gossipcop': row(cs.load_gossipcop())}
    st = {}
    W = cs.load_weibo(stats=st)
    res['weibo'] = row(W)
    res['weibo_loader'] = st
    lo, hi = [datetime.strptime(x, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp() / 86400
              for x in ('2010-12-01', '2014-04-30')]
    res['weibo_window'] = row([c for c in W if lo <= c['date'] <= hi])
    res['weibo_window']['window'] = ['2010-12-01', '2014-04-30']
    for k, v in res.items():
        print(k, v)
    json.dump(res, open('results/confound_table.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
