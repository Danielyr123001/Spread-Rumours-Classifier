#!/usr/bin/env python3
"""Amplification attacks on detectors built on the fingerprint's features.

Bots add reshares to fake test stories at times the adversary picks. The
threshold is fixed on clean real test stories at 10% false alarms, and the
same bots are also added to real stories as a control.

    python redteam.py
"""
import argparse, json, sys, time, warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascades import apply_view, load_gossipcop  # noqa: E402
from fingerprint import Fingerprint, featurise  # noqa: E402

warnings.filterwarnings('ignore')
BUDGETS = [0, 1, 2, 5, 10, 20, 50]
FRACS = [0.05, 0.1, 0.25, 0.5]
GRID = np.unique(np.r_[1, np.logspace(0, np.log10(7 * 86400), 41)])
VIEWS = {'whole': 'whole', '1h': 'h:1', 'first10': 'k:10'}


def add_reshares(c, offsets, tree='root'):
    offsets = np.sort(np.asarray(offsets, float))
    b = len(offsets)
    if b == 0:
        return c
    n = len(c['t'])
    t = np.r_[c['t'], c['t'][0] + offsets]
    o = np.argsort(t, kind='stable')
    d = dict(c); d['t'] = t[o]
    if c['parent'] is not None:
        if tree == 'root':
            pnew = -np.ones(b, int)
        else:  # chain, each bot reshares the previous one
            pnew = np.r_[-1, n + np.arange(b - 1)]
        p = np.r_[c['parent'], pnew]
        inv = np.empty(n + b, int); inv[o] = np.arange(n + b)
        d['parent'] = np.array([-1 if p[i] < 0 else inv[p[i]] for i in o])
    return d


def naive(rng, b, window):
    return rng.uniform(1, window, b)


class Mimic:
    def __init__(self, real_train):
        pool = []
        for c in real_train:
            r = c['t'] - c['t'][0]
            pool.append(r[(r > 0) & (r <= 86400)])
        self.pool = np.concatenate(pool)
        self.pool = np.maximum(self.pool, 1.0)

    def __call__(self, rng, b):
        return rng.choice(self.pool, b)


class Detector:
    def __init__(self, kind, parts, view):
        self.kind, self.parts, self.view = kind, list(parts), view

    def feats(self, cs):
        v = [apply_view(c, self.view, strict=False) for c in cs]
        return featurise(v, self.parts)

    def fit(self, cs, y):
        F = self.feats(cs)
        if self.kind == 'FP':
            self.m = Fingerprint(self.parts).fit(F, y)
        else:
            self.m = HistGradientBoostingClassifier(max_depth=3, random_state=0).fit(
                np.hstack([F[p] for p in self.parts]), y)
        return self

    def score_F(self, F):
        if self.kind == 'FP':
            return self.m.score(F)
        return self.m.predict_proba(np.hstack([F[p] for p in self.parts]))[:, 1]

    def score(self, cs):
        return self.score_F(self.feats(cs))

    def contributions(self, cs):
        return self.m.contributions(self.feats(cs)) if self.kind == 'FP' else None


def adaptive(det, c, budgets, tree, greedy_bmax):
    """lowest score over all bots at one offset, bots spread evenly up to that
    offset, and a greedy sequence. Sees the whole cascade, so an upper bound."""
    gs, _ = greedy(det, c, greedy_bmax, tree)
    best = {}
    for b in budgets:
        if b == 0:
            best[0] = gs[0]; continue
        cand = [add_reshares(c, np.full(b, g), tree) for g in GRID] + \
               [add_reshares(c, np.linspace(1, g, b), tree) for g in GRID]
        s = det.score(cand)
        best[b] = float(min(s.min(), gs[b] if b <= greedy_bmax else np.inf))
    return best


def greedy(det, c, bmax, tree):
    chosen, scores = [], [float(det.score([c])[0])]
    for _ in range(bmax):
        cand = [add_reshares(c, chosen + [g], tree) for g in GRID]
        s = det.score(cand)
        j = int(np.argmin(s)); chosen.append(float(GRID[j])); scores.append(float(s[j]))
    return scores, chosen


def evaluate(det, fake, real, thr, attack_fn, budgets, draws, tree, rng, frac=False, contrib=False):
    """share of fake stories still flagged, AUC and false alarms on real stories
    with the same bots, per budget, averaged over draws"""
    s_real = det.score(real)
    out = {}
    for b in budgets:
        tp, au, fa, con = [], [], [], []
        for _ in range(draws if b else 1):
            bb = (lambda c: int(np.ceil(b * len(c['t'])))) if frac else (lambda c: b)
            A = [add_reshares(c, attack_fn(rng, bb(c)), tree) for c in fake]
            sa = det.score(A)
            tp.append(float((sa > thr).mean()))
            au.append(float(roc_auc_score(np.r_[np.ones(len(sa)), np.zeros(len(s_real))], np.r_[sa, s_real])))
            R = [add_reshares(c, attack_fn(rng, bb(c)), tree) for c in real]
            fa.append(float((det.score(R) > thr).mean()))
            if contrib and det.kind == 'FP':
                con.append({p: float(v.mean()) for p, v in det.contributions(A).items()})
        r = dict(tpr10=float(np.mean(tp)), tpr10_sd=float(np.std(tp)), auc=float(np.mean(au)),
                 auc_sd=float(np.std(au)), fa_real=float(np.mean(fa)), fa_real_sd=float(np.std(fa)))
        if con:
            r['contrib'] = {p: float(np.mean([x[p] for x in con])) for p in con[0]}
        out[str(b)] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='3 draws, fewer detectors (smoke test)')
    ap.add_argument('--draws', type=int, default=10)
    ap.add_argument('--greedy_bmax', type=int, default=20)
    ap.add_argument('--out', default='results/redteam.json')
    ap.add_argument('--dataset', default='gossipcop')
    ap.add_argument('--window', default=None, help='YYYY-MM-DD,YYYY-MM-DD (stories first reshared in this period)')
    ap.add_argument('--no_adaptive', action='store_true')
    ap.add_argument('--dets', default=None, help='comma list of detector names to run')
    a = ap.parse_args()
    draws = 3 if a.quick else a.draws
    if a.dataset == 'gossipcop':
        C = load_gossipcop(upfd_raw='data/upfd/gossipcop/raw', min_n=10)
    else:
        from cascades import load_weibo
        C = load_weibo(min_n=10)
    if a.window:
        from datetime import datetime, timezone
        lo, hi = [datetime.strptime(x, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp() / 86400 for x in a.window.split(',')]
        C = [c for c in C if lo <= c['date'] <= hi]
    y = np.array([c['label'] for c in C])
    o = np.argsort([c['date'] for c in C], kind='stable'); cut = int(.7 * len(o))
    tr, te = o[:cut], o[cut:]
    Ctr = [C[i] for i in tr]; ytr = y[tr]
    fake = [C[i] for i in te if y[i] == 1]; real = [C[i] for i in te if y[i] == 0]
    mimic = Mimic([c for c, l in zip(Ctr, ytr) if l == 0])
    print(f'{a.dataset} {a.window or ""} >= 10 reshares: {len(C)}; train {len(tr)}, test {len(te)} ({len(fake)} fake)')
    res = dict(dataset=a.dataset, window=a.window, n_real_test=len(real), n=len(C), n_train=len(tr), n_test=len(te), n_fake_test=len(fake), draws=draws,
               mimic_pool_median_min=float(np.median(mimic.pool) / 60), results={})

    rng_adv = np.random.default_rng(123)
    adv = [add_reshares(c, naive(rng_adv, int(rng_adv.choice([1, 2, 5, 10, 20, 50])),
                                 float(rng_adv.choice([600, 3600]))), 'root')
           for c, l in zip(Ctr, ytr) if l == 1]
    Ctr_adv = Ctr + adv; ytr_adv = np.r_[ytr, np.ones(len(adv), int)]

    ALL = ['context', 'burst', 'branch']
    dets = {'FP': ('FP', ALL, False), 'GBT': ('GBT', ALL, False),
            'FP-advtrain': ('FP', ALL, True), 'GBT-advtrain': ('GBT', ALL, True),
            'FP-noburst': ('FP', ['context', 'branch'], False), 'GBT-noburst': ('GBT', ['context', 'branch'], False),
            'GBT-burst': ('GBT', ['burst'], False),
            'FP-branch': ('FP', ['branch'], False), 'GBT-branch': ('GBT', ['branch'], False)}
    if a.quick:
        dets = {k: dets[k] for k in ('FP', 'GBT', 'GBT-noburst')}
    if a.dets:
        dets = {k: dets[k] for k in a.dets.split(',')}
    for vname, view in VIEWS.items():
        for dname, (kind, parts, advt) in dets.items():
            t0 = time.time()
            det = Detector(kind, parts, view).fit(Ctr_adv if advt else Ctr, ytr_adv if advt else ytr)
            s_real = det.score(real); s_fake = det.score(fake)
            thr = float(np.quantile(s_real, 0.9))
            yy = np.r_[np.ones(len(fake)), np.zeros(len(real))]
            r = dict(clean_auc=float(roc_auc_score(yy, np.r_[s_fake, s_real])),
                     clean_tpr10=float((s_fake > thr).mean()), attacks={})
            rng = np.random.default_rng(0)
            contrib = kind == 'FP'
            r['attacks']['naive-10m'] = evaluate(det, fake, real, thr, lambda g, b: naive(g, b, 600), BUDGETS, draws, 'root', rng, contrib=contrib)
            r['attacks']['naive-60m'] = evaluate(det, fake, real, thr, lambda g, b: naive(g, b, 3600), BUDGETS, draws, 'root', rng)
            r['attacks']['mimicry'] = evaluate(det, fake, real, thr, mimic, BUDGETS, draws, 'root', rng, contrib=contrib)
            r['attacks']['naive-10m-frac'] = evaluate(det, fake, real, thr, lambda g, b: naive(g, b, 600), FRACS, draws, 'root', rng, frac=True)
            if 'branch' in parts:
                r['attacks']['naive-10m-chain'] = evaluate(det, fake, real, thr, lambda g, b: naive(g, b, 600), BUDGETS, draws, 'chain', rng, contrib=contrib)
            if not a.no_adaptive and dname in ('FP', 'GBT', 'FP-advtrain', 'GBT-advtrain', 'GBT-noburst', 'FP-noburst'):
                G = [adaptive(det, c, BUDGETS, 'root', a.greedy_bmax) for c in fake]
                r['attacks']['adaptive'] = {str(b): dict(tpr10=float(np.mean([g[b] > thr for g in G])))
                                            for b in BUDGETS}
            res['results'][f'{vname}/{dname}'] = r
            tl = lambda k: ' '.join(f'{v["tpr10"]:.2f}' for v in r['attacks'][k].values())
            print(f'[{vname:7s} {dname:13s}] clean AUC {r["clean_auc"]:.3f} tpr10 {r["clean_tpr10"]:.2f} | '
                  f'naive10 {tl("naive-10m")} | mimic {tl("mimicry")} | '
                  + (f'adaptive {tl("adaptive")} | ' if 'adaptive' in r['attacks'] else '')
                  + f'({time.time() - t0:.0f}s)', flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)
    res['max_tpr10_sd'] = max(v.get('tpr10_sd', 0) for k in res['results'] for x in res['results'][k]['attacks'].values() for v in x.values())
    json.dump(res, open(a.out, 'w'), indent=1)
    print('budgets', BUDGETS, 'fractions', FRACS)


if __name__ == '__main__':
    main()
