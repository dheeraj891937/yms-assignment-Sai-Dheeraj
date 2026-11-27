#!/usr/bin/env python3
"""Hypothesis tests against the submitted model (implied vol + log_own_w), training dates only.

  python research/experiments.py

Reuses model.py and train.py without changing them. Each hypothesis is one change to the baseline,
judged on leave-one-month-out predictions with the same rules as train.py:
  1. lower out-of-sample log-loss   2. lower in >= 6 of 8 months
  3. beats 10 shuffled copies (feature hypotheses only)   4. same weight sign in all folds (same)
plus the score at the 95% precision rule, for information.

  H1 free slope on implied vol   add log_sd = log(sd / 1.25%) as a feature: sd_eff = sd^(1+w) ...
  H2 28-day window               log_own_w averaged over 28 instead of 14 calendar days (replacement)
  H3 fit on move size            same features, fitted by least squares on log(max_move / sd) with the
                                 empirical residual distribution, instead of on True/False
"""
import bisect
import csv
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import model  # noqa: E402
import train  # noqa: E402
from train import evaluate, leave_one_month_out, log_loss, shuffled, solve, summary  # noqa: E402

DRAWS, PLACEBOS = 2000, 10


def verdict(res, base, months, feat=None, rows=None, feats=None):
    wins = sum(res['month_loss'][m] < base['month_loss'][m] for m in months)
    checks = {'1 log-loss': res['loss'] < base['loss'], '2 months': wins >= 6}
    line = 'change in log-loss %+.4f, better in %d/8 months' % (res['loss'] - base['loss'], wins)
    if feat:
        rng = random.Random(1)
        placebo = min(log_loss(rows, leave_one_month_out(shuffled(rows, feat, rng), feats)[0]) for _ in range(PLACEBOS))
        w = [fw[feat] for fw in res['weights'].values()]
        checks['3 placebo'] = res['loss'] < placebo
        checks['4 sign'] = min(w) > 0 or max(w) < 0
        line += ', vs best placebo %+.4f, weight %+.3f [%+.3f, %+.3f]' % (res['loss'] - placebo, sum(w) / len(w), min(w), max(w))
    failed = [k for k, ok in checks.items() if not ok]
    print('  ' + line)
    print('  ' + summary(res))
    print('  VERDICT: %s' % ('KEEP' if not failed else 'reject (fails %s)' % ', '.join(failed)))


def add_log_sd(rows):
    for r in rows:
        r['f']['log_sd'] = math.log(r['f']['sd'] / 0.0125)
    return rows


def size_fit_probs(rows, features, max_move):
    """H3: least squares of log(max_move / sd) on the features, leave-one-month-out; p from the
    fold's empirical residual distribution: P(resid > log(2% / sd) - mu)."""
    p = [None] * len(rows)
    for m in sorted({r['month'] for r in rows}):
        tr = [r for r in rows if r['month'] != m]
        xs = [[1.0] + [r['f'][k] for k in features] for r in tr]
        ys = [math.log(max(max_move[(r['date'], r['info']['name'])], 1e-4) / r['f']['sd']) for r in tr]
        a = [[sum(x[i] * x[j] for x in xs) for j in range(len(xs[0]))] for i in range(len(xs[0]))]
        b = [sum(x[i] * y for x, y in zip(xs, ys)) for i in range(len(xs[0]))]
        w = solve(a, b)
        resid = sorted(y - sum(wi * xi for wi, xi in zip(w, x)) for x, y in zip(xs, ys))
        n = len(resid)
        for i, r in enumerate(rows):
            if r['month'] == m:
                mu = w[0] + sum(wi * r['f'][k] for wi, k in zip(w[1:], features))
                cut = math.log(model.BAND / r['f']['sd']) - mu
                above = n - bisect.bisect_right(resid, cut)
                p[i] = min(max((above + 0.5) / (n + 1), 1e-6), 1 - 1e-6)
    return p


def from_probs(rows, p):
    months = sorted({r['month'] for r in rows})
    res = dict(p=p, loss=log_loss(rows, p), walk_forward=float('nan'),
               month_loss={m: log_loss([r for r in rows if r['month'] == m], [q for r, q in zip(rows, p) if r['month'] == m])
                           for m in months})
    res['threshold'] = train.choose_threshold(train.bootstrap(rows, p, train.GRID, DRAWS))
    res['pooled'] = train.pooled(rows, [q > res['threshold']['threshold'] for q in p])
    return res


def main():
    rows = add_log_sd(train.load_rows())
    months = sorted({r['month'] for r in rows})
    base_feats = ['log_own_w']
    base = evaluate(rows, base_feats, DRAWS)
    print('BASELINE (submitted model: const, log_own_w)\n  ' + summary(base))

    print('\nH1 free slope on implied vol: + log_sd')
    feats = base_feats + ['log_sd']
    verdict(evaluate(rows, feats, DRAWS), base, months, 'log_sd', rows, feats)

    print('\nH2 28-day window for log_own_w (replaces the 14-day one)')
    model.WINDOW_DAYS = 28
    rows28 = add_log_sd(train.load_rows())
    model.WINDOW_DAYS = 14
    verdict(evaluate(rows28, base_feats, DRAWS), base, months)

    print('\nH3 fit on move size instead of True/False (same features)')
    with open(train.LABELS, newline='') as f:
        max_move = {(r['date'], r['name']): float(r['max_move_pct']) / 100 for r in csv.DictReader(f)}
    verdict(from_probs(rows, size_fit_probs(rows, base_feats, max_move)), base, months)


if __name__ == '__main__':
    main()
