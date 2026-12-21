#!/usr/bin/env python3
"""Evasion and discrediting, retraining, and an anomaly check.

Same split and threshold as redteam.py. Discrediting adds bots to real stories.
The anomaly score is the fingerprint distance to the nearer class mean, with a
threshold that flags 5% of clean test stories. advtrain adds attacked copies of
fake training stories, advtrain2 also of real ones.

"""
import argparse, json, sys, time, warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascades import apply_view, load_gossipcop  # noqa: E402
from fingerprint import Fingerprint, featurise  # noqa: E402
from redteam import GRID, Detector, Mimic, add_reshares, naive  # noqa: E402

warnings.filterwarnings('ignore')
BUDGETS = [0, 1, 2, 5, 10, 20, 50]
PARTS = ['context', 'burst', 'branch']


class Anomaly:
    def __init__(self, view):
        self.view = view

    def feats(self, cs):
        return featurise([apply_view(c, self.view, strict=False) for c in cs], PARTS)

    def fit(self, cs, y):
        self.fp = Fingerprint(PARTS).fit(self.feats(cs), y)
        return self

    def score(self, cs):
        D = self.fp.distances(self.feats(cs))
        return np.min(sum(D.values()), axis=1)

    def part_scores(self, cs):
        return {p: d.min(1) for p, d in self.fp.distances(self.feats(cs)).items()}


def placements(c, b, tree):
    return [add_reshares(c, np.full(b, g), tree) for g in GRID] + \
           [add_reshares(c, np.linspace(1, g, b), tree) for g in GRID]


def random_attack(det, anom, stories, thr, a_thr, fn, tree, draws, rng):
    out = {}
    for b in BUDGETS:
        f, an, either = [], [], []
        for _ in range(draws if b else 1):
            A = [add_reshares(c, fn(rng, b), tree) for c in stories]
            s, a = det.score(A), anom.score(A)
            f.append(float((s > thr).mean())); an.append(float((a > a_thr).mean()))
            either.append(float(((s > thr) | (a > a_thr)).mean()))
        out[str(b)] = dict(flagged=float(np.mean(f)), flagged_sd=float(np.std(f)),
                           anomalous=float(np.mean(an)), anomalous_sd=float(np.std(an)),
                           flagged_or_anomalous=float(np.mean(either)))
    return out


def aware(det, anom, stories, thr, a_thr, goals):
    """max/min: highest/lowest detector score over the placements.
    The -stealth goals only keep placements the anomaly check accepts."""
    out = {g: {} for g in goals}
    view = det.view
    for b in BUDGETS:
        rec = {g: ([], []) for g in goals}
        for c in stories:
            cand = [c] if b == 0 else [c] + placements(c, b, 'root') + placements(c, b, 'chain')
            F = featurise([apply_view(x, view, strict=False) for x in cand], PARTS)
            s = det.score_F(F)
            an = np.min(sum(anom.fp.distances(F).values()), axis=1)
            for g in goals:
                if g in ('min-stealth', 'max-stealth'):
                    idx = np.where(an <= a_thr)[0]
                    idx = np.r_[0, idx[idx > 0]] if b > 0 else np.array([0])
                    j = idx[np.argmin(s[idx])] if g == 'min-stealth' else idx[np.argmax(s[idx])]
                else:
                    idx = np.arange(1, len(cand)) if b > 0 else np.array([0])
                    j = idx[np.argmax(s[idx])] if g == 'max' else idx[np.argmin(s[idx])]
                rec[g][0].append(s[j] > thr); rec[g][1].append(an[j] > a_thr)
        for g in goals:
            out[g][str(b)] = dict(flagged=float(np.mean(rec[g][0])), anomalous=float(np.mean(rec[g][1])))
            out[g].setdefault('_per_story', {})[str(b)] = np.array(rec[g][0], bool)
    # with budget b the attacker may also use fewer bots
    for g in goals:
        ps = out[g].pop('_per_story')
        hit = np.zeros(len(stories), bool) if g.startswith('max') else np.ones(len(stories), bool)
        for b in BUDGETS:
            if g.startswith('max'):
                hit = hit | ps[str(b)]
            else:
                hit = hit & ps[str(b)]
            out[g][str(b)]['flagged_upto'] = float(hit.mean())
    return out


def run_detector(det, anom, a_thr, fake, real, mimic_real, mimic_fake, draws):
    s_real, s_fake = det.score(real), det.score(fake)
    thr = float(np.quantile(s_real, 0.9))
    yy = np.r_[np.ones(len(fake)), np.zeros(len(real))]
    r = dict(clean_auc=float(roc_auc_score(yy, np.r_[s_fake, s_real])), clean_tpr10=float((s_fake > thr).mean()))
    rng = np.random.default_rng(7)
    early = lambda g, b: naive(g, b, 600)
    r['discredit'] = {
        'early-10m': random_attack(det, anom, real, thr, a_thr, early, 'root', draws, rng),
        'early-10m-chain': random_attack(det, anom, real, thr, a_thr, early, 'chain', draws, rng),
        'late-1d7d': random_attack(det, anom, real, thr, a_thr, lambda g, b: g.uniform(86400, 7 * 86400, b), 'root', draws, rng),
        'mimicry-fake': random_attack(det, anom, real, thr, a_thr, mimic_fake, 'root', draws, rng),
    }
    r['evade'] = {
        'naive-10m': random_attack(det, anom, fake, thr, a_thr, early, 'root', draws, rng),
        'naive-60m': random_attack(det, anom, fake, thr, a_thr, lambda g, b: naive(g, b, 3600), 'root', draws, rng),
        'mimicry': random_attack(det, anom, fake, thr, a_thr, mimic_real, 'root', draws, rng),
    }
    dis = aware(det, anom, real, thr, a_thr, ['max', 'max-stealth'])
    r['discredit']['aware-max'], r['discredit']['aware-max-stealth'] = dis['max'], dis['max-stealth']
    ev = aware(det, anom, fake, thr, a_thr, ['min', 'min-stealth'])
    r['evade']['aware-min'], r['evade']['aware-min-stealth'] = ev['min'], ev['min-stealth']
    return r


def attacked_copies(stories, seed):
    rng = np.random.default_rng(seed)
    return [add_reshares(c, naive(rng, int(rng.choice([1, 2, 5, 10, 20, 50])), float(rng.choice([600, 3600]))), 'root')
            for c in stories]


DETECTORS = {'GBT': ('GBT', 'clean'), 'GBT-advtrain': ('GBT', 'adv1'), 'GBT-advtrain2': ('GBT', 'adv2'),
             'FP': ('FP', 'clean'), 'FP-advtrain': ('FP', 'adv1'), 'FP-advtrain2': ('FP', 'adv2')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draws', type=int, default=10)
    ap.add_argument('--views', default='whole,first10')
    ap.add_argument('--dets', default=','.join(DETECTORS))
    ap.add_argument('--out', default='results/dilemma_stealth.json')
    ap.add_argument('--fresh', action='store_true', help='recompute detectors already in the output file')
    a = ap.parse_args()
    VIEWS = {'whole': 'whole', 'first10': 'k:10'}
    C = load_gossipcop(upfd_raw='data/upfd/gossipcop/raw', min_n=10)
    y = np.array([c['label'] for c in C])
    o = np.argsort([c['date'] for c in C], kind='stable'); cut = int(.7 * len(o))
    tr, te = o[:cut], o[cut:]
    Ctr = [C[i] for i in tr]; ytr = y[tr]
    fake = [C[i] for i in te if y[i] == 1]; real = [C[i] for i in te if y[i] == 0]
    tr_fake = [c for c, l in zip(Ctr, ytr) if l == 1]; tr_real = [c for c, l in zip(Ctr, ytr) if l == 0]
    mimic_real, mimic_fake = Mimic(tr_real), Mimic(tr_fake)
    adv_fake = attacked_copies(tr_fake, 123)  # same copies as redteam.py
    adv_real = attacked_copies(tr_real, 124)
    TRAIN = {'clean': (Ctr, ytr),
             'adv1': (Ctr + adv_fake, np.r_[ytr, np.ones(len(adv_fake), int)]),
             'adv2': (Ctr + adv_fake + adv_real, np.r_[ytr, np.ones(len(adv_fake), int), np.zeros(len(adv_real), int)])}
    ref = json.load(open('results/redteam.json'))['results'] if Path('results/redteam.json').exists() else {}

    res = dict(n_fake_test=len(fake), n_real_test=len(real), draws=a.draws, anomaly_rate=0.05, results={})
    if Path(a.out).exists() and not a.fresh:
        res = json.load(open(a.out))
    for vname in a.views.split(','):
        view = VIEWS[vname]
        anom = Anomaly(view).fit(Ctr, ytr)
        a_thr = float(np.quantile(np.r_[anom.score(fake), anom.score(real)], 0.95))
        vr = res['results'].setdefault(vname, dict(detectors={}))
        vr.update(anomaly_threshold=a_thr, anomalous_clean_fake=float((anom.score(fake) > a_thr).mean()),
                  anomalous_clean_real=float((anom.score(real) > a_thr).mean()))
        for dname in a.dets.split(','):
            kind, train = DETECTORS[dname]
            det = Detector(kind, PARTS, view).fit(*TRAIN[train])
            old = vr['detectors'].get(dname)
            if old is not None and 'aware-max-stealth' in old['discredit']:
                if 'clean_auc' not in old:
                    s_real, s_fake = det.score(real), det.score(fake)
                    old['clean_auc'] = float(roc_auc_score(np.r_[np.ones(len(fake)), np.zeros(len(real))], np.r_[s_fake, s_real]))
                    json.dump(res, open(a.out, 'w'), indent=1)
                continue
            t0 = time.time()
            r = run_detector(det, anom, a_thr, fake, real, mimic_real, mimic_fake, a.draws)
            key = f'{vname}/{dname}'
            if key in ref:
                r['matches_redteam'] = bool(abs(ref[key]['clean_tpr10'] - r['clean_tpr10']) < 1e-9)
            vr['detectors'][dname] = r
            f = lambda d, k, q='flagged': ' '.join(f'{d[k][b][q]:.2f}' for b in map(str, BUDGETS))
            print(f'[{key:20s}] clean AUC {r["clean_auc"]:.3f} tpr {r["clean_tpr10"]:.2f} match={r.get("matches_redteam")} ({time.time() - t0:.0f}s)')
            for k in r['discredit']:
                print(f'   discredit {k:17s} real flagged {f(r["discredit"], k)} | anomalous {f(r["discredit"], k, "anomalous")}')
            for k in r['evade']:
                print(f'   evade     {k:17s} fake flagged {f(r["evade"], k)} | anomalous {f(r["evade"], k, "anomalous")}', flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)
    print('budgets', BUDGETS)


if __name__ == '__main__':
    main()
