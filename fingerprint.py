#!/usr/bin/env python3
"""Diffusion fingerprint: three feature parts and a block-diagonal LDA.

Each part p has its own shrunk within-class covariance, so the score
D(x, real) - D(x, fake) is an exact sum of one contribution per part.
Positive scores point to fake.
"""
import numpy as np
from sklearn.covariance import ledoit_wolf

H, D = 3600.0, 86400.0

CONTEXT_NAMES = ['log_n', 'log_span']
BURST_NAMES = ['log_t5', 'log_t10', 'log_t20', 'share_1h', 'share_1d'] + \
    [f'q{q}' for q in range(10, 100, 10)] + ['burstiness', 'tied_share']
BRANCH_NAMES = ['resharer_share', 'mean_branching', 'root_child_share',
                'depth1', 'depth2', 'depth3', 'depth4', 'depth5plus',
                'mean_depth', 'max_depth', 'structural_virality']


def context_feats(t):
    r = t - t[0]
    return np.array([np.log(len(t)), np.log1p(r[-1])])


def burst_feats(t):
    if len(t) < 2:
        t = np.r_[t, t]
    r = t - t[0]; n = len(r); T = max(r[-1], 1.0)
    gaps = np.diff(r)
    b = (gaps.std() - gaps.mean()) / (gaps.std() + gaps.mean() + 1e-9)
    absf = [np.log1p(r[min(k, n) - 1]) for k in (5, 10, 20)] + \
        [float((r <= H).mean()), float((r <= D).mean())]
    norm = list(np.quantile(r / T, np.arange(.1, .95, .1))) + [b, float((gaps == 0).mean())]
    return np.array(absf + norm)


def branch_feats(parent):
    # node 0 is the source post, reshare i is node i + 1
    m = len(parent)
    n = m + 1
    par = np.r_[-1, np.where(parent < 0, 0, parent + 1)]
    depth = np.zeros(n); outdeg = np.zeros(n); sub = np.ones(n)
    for v in range(1, n):                      # parents precede children
        depth[v] = depth[par[v]] + 1; outdeg[par[v]] += 1
    for v in range(n - 1, 0, -1):
        sub[par[v]] += sub[v]
    dn = depth[1:]
    wiener = float((sub[1:] * (n - sub[1:])).sum())
    f = [float((outdeg[1:] > 0).sum()) / m,
         float(outdeg[outdeg > 0].mean()),
         float(outdeg[0]) / m,
         *[float((dn == k).sum()) / m for k in (1, 2, 3, 4)],
         float((dn >= 5).sum()) / m,
         float(dn.mean()), float(dn.max()),
         wiener / max(n * (n - 1) / 2, 1)]
    return np.nan_to_num(np.array(f))


def featurise(cascades, parts=('context', 'burst', 'branch')):
    out = {}
    if 'context' in parts:
        out['context'] = np.array([context_feats(c['t']) for c in cascades])
    if 'burst' in parts:
        out['burst'] = np.array([burst_feats(c['t']) for c in cascades])
    if 'branch' in parts:
        if any(c['parent'] is None for c in cascades):
            raise ValueError('branch part needs parents')
        out['branch'] = np.array([branch_feats(c['parent']) for c in cascades])
    return out


class Fingerprint:
    def __init__(self, parts):
        self.parts = list(parts)

    def fit(self, F, y):
        y = np.asarray(y)
        self.mu_, self.sd_, self.P_, self.m_ = {}, {}, {}, {}
        for p in self.parts:
            X = F[p]
            mu, sd = X.mean(0), X.std(0)
            sd[sd < 1e-9] = 1.0
            Z = (X - mu) / sd
            m = {c: Z[y == c].mean(0) for c in (0, 1)}
            R = np.vstack([Z[y == c] - m[c] for c in (0, 1)])
            S, _ = ledoit_wolf(R, assume_centered=True)
            S += 1e-6 * np.eye(len(S))
            self.mu_[p], self.sd_[p], self.m_[p] = mu, sd, m
            self.P_[p] = np.linalg.inv(S)
        self.W_ = {p: np.linalg.cholesky(self.P_[p]) for p in self.parts}
        self.Ztr_ = self._white(F)
        self.ytr_ = y
        return self

    def _z(self, F, p):
        return (F[p] - self.mu_[p]) / self.sd_[p]

    def _white(self, F):
        return np.hstack([self._z(F, p) @ self.W_[p] for p in self.parts])

    def distances(self, F):
        """squared distance to the real (0) and fake (1) means, per part"""
        out = {}
        for p in self.parts:
            Z = self._z(F, p)
            out[p] = np.stack([np.einsum('ij,jk,ik->i', Z - self.m_[p][c], self.P_[p], Z - self.m_[p][c])
                               for c in (0, 1)], 1)
        return out

    def contributions(self, F):
        return {p: d[:, 0] - d[:, 1] for p, d in self.distances(F).items()}

    def score(self, F):
        return sum(self.contributions(F).values())

    def nearest(self, F, k=3):
        Z = self._white(F)
        d = ((Z[:, None, :] - self.Ztr_[None]) ** 2).sum(-1)
        return np.argsort(d, 1)[:, :k]

    def direction(self):
        """standardised mean difference fake - real, per part"""
        return {p: self.m_[p][1] - self.m_[p][0] for p in self.parts}
