#!/usr/bin/env python3
"""Fit the model on the clean training dates, validate it, choose the threshold, write params.json.

  python train.py              # reproduces params.json (add --skip-candidates to skip the feature tests)

Reads only data/ (training dates), never evaluator/data/ (test dates).

Uses the 68 training dates with complete info files; the 29 blanked ones are left out.

Each candidate feature in model.py is added to the base model and kept only if:
  1. it lowers log-loss when each month is held out in turn (fit on 7 months, predict the 8th)
  2. it lowers log-loss in at least 6 of the 8 months
  3. it beats 10 copies of itself shuffled at random (across days for market features, across stocks
     within a day for stock features)
  4. its weight has the same sign in all 8 folds
A walk-forward check (fit on earlier months, predict the next) is also printed.

The cut: pick 41 training days at random 2,000 times (the test set has 41 days) and use the held-out
predictions. Take the cut with the best average score among those where precision is above 0.60 in
at least 95% of these picks. Whole days are picked because stocks on the same day move together.
"""
import argparse
import collections
import csv
import json
import math
import os
import random

from model import BAND, day_features, info_dates, num, predict_prob, read_info, touch_prob, touch_slope

HERE = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(HERE, 'data', 'historical_info')
LABELS = os.path.join(HERE, 'data', 'train_labels.csv')
MIN_PRECISION, PASS_PROB, TEST_DAYS = 0.60, 0.95, 41
GRID = [round(0.40 + 0.005 * i, 3) for i in range(91)]  # thresholds on p: 0.40 .. 0.85
CANDIDATES = [('log_own', 'own realised/implied, yesterday'), ('log_own_w', 'own realised/implied, 2 weeks'),
              ('log_rho', 'market realised/implied, yesterday'), ('log_rho_w', 'market realised/implied, 2 weeks'),
              ('log_mkt', 'market realised level, yesterday'), ('log_mkt_w', 'market realised level, 2 weeks')]
MARKET_FEATURES = {'log_rho', 'log_rho_w', 'log_mkt', 'log_mkt_w'}


def load_rows():
    moved = {}
    with open(LABELS, newline='') as f:
        for r in csv.DictReader(f):
            moved[(r['date'], r['name'])] = r['moved'] == 'True'
    rows = []
    for d in info_dates(HIST):
        info = read_info(HIST, d)
        if not any(r['vix_asof'] for r in info):  # blanked date
            continue
        feats = day_features(HIST, d)
        for r in info:
            if feats[r['name']] is not None:
                rows.append(dict(date=d, month=d[:6], y=moved[(d, r['name'])], f=feats[r['name']], info=r))
    return rows


def score(prec, rec):
    return math.sqrt(1 / (0.75 / prec + 0.25 / rec)) if prec > 0 and rec > 0 else 0.0


def log_loss(rows, p):
    return -sum(math.log(q if r['y'] else 1 - q) for r, q in zip(rows, p)) / len(rows)


def solve(a, b):
    """Solve a x = b by Gaussian elimination (a is small and positive definite)."""
    n = len(b)
    m = [row[:] + [v] for row, v in zip(a, b)]
    for i in range(n):
        for j in range(i + 1, n):
            f = m[j][i] / m[i][i]
            for c in range(i, n + 1):
                m[j][c] -= f * m[i][c]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (m[i][n] - sum(m[i][c] * x[c] for c in range(i + 1, n))) / m[i][i]
    return x


def fit(rows, features):
    """Maximum-likelihood weights by Fisher scoring, halving the step if the fit gets worse."""
    keys = ['const'] + features
    xs = [[1.0] + [r['f'][k] for k in features] for r in rows]
    w = [0.0] * len(keys)

    def probs(w):
        return [predict_prob(r['f'], dict(zip(keys, w))) for r in rows]

    loss = log_loss(rows, probs(w))
    for _ in range(100):
        grad = [0.0] * len(keys)
        info = [[0.0] * len(keys) for _ in keys]
        for r, x in zip(rows, xs):
            z = BAND / (r['f']['sd'] * math.exp(sum(a * b for a, b in zip(w, x))))
            p = touch_prob(z)
            dp = -z * touch_slope(z)  # d p / d log(sd_eff)
            v = p * (1 - p)
            for i in range(len(keys)):
                grad[i] += (r['y'] - p) / v * dp * x[i]
                for j in range(len(keys)):
                    info[i][j] += dp * dp / v * x[i] * x[j]
        step, t = solve(info, grad), 1.0
        while True:
            new_w = [a + t * b for a, b in zip(w, step)]
            new_loss = log_loss(rows, probs(new_w))
            if new_loss <= loss + 1e-12 or t < 1e-6:
                break
            t /= 2
        w, loss = new_w, new_loss
        if max(abs(t * b) for b in step) < 1e-7:
            break
    return dict(zip(keys, w))


def leave_one_month_out(rows, features):
    p, weights = [None] * len(rows), {}
    for m in sorted({r['month'] for r in rows}):
        weights[m] = w = fit([r for r in rows if r['month'] != m], features)
        for i, r in enumerate(rows):
            if r['month'] == m:
                p[i] = predict_prob(r['f'], w)
    return p, weights


def walk_forward(rows, features, first=2):
    months = sorted({r['month'] for r in rows})
    held, p = [], []
    for k in range(first, len(months)):
        w = fit([r for r in rows if r['month'] in months[:k]], features)
        for r in rows:
            if r['month'] == months[k]:
                held.append(r)
                p.append(predict_prob(r['f'], w))
    return log_loss(held, p)


def shuffled(rows, feature, rng):
    """A copy of rows with one feature shuffled: across days for market features (which are the
    same for every stock on a day), across stocks within each day for stock features."""
    out = [dict(r, f=dict(r['f'])) for r in rows]
    by_day = collections.defaultdict(list)
    for r in out:
        by_day[r['date']].append(r)
    if feature in MARKET_FEATURES:
        days = sorted(by_day)
        vals = [by_day[d][0]['f'][feature] for d in days]
        rng.shuffle(vals)
        for d, v in zip(days, vals):
            for r in by_day[d]:
                r['f'][feature] = v
    else:
        for rs in by_day.values():
            vals = [r['f'][feature] for r in rs]
            rng.shuffle(vals)
            for r, v in zip(rs, vals):
                r['f'][feature] = v
    return out


def bootstrap(rows, p, grid, draws, seed=0):
    """For each threshold, over `draws` resampled test sets of 41 whole days: the share with
    precision > 0.60, the mean score and the 5th-percentile precision."""
    days = sorted({r['date'] for r in rows})
    idx = {d: i for i, d in enumerate(days)}
    movers = [0] * len(days)
    flagged = [[0] * len(grid) for _ in days]
    hits = [[0] * len(grid) for _ in days]
    for r, q in zip(rows, p):
        i = idx[r['date']]
        movers[i] += r['y']
        for t, th in enumerate(grid):
            if q > th:
                flagged[i][t] += 1
                hits[i][t] += r['y']
    rng = random.Random(seed)
    passed, total, precs = [0] * len(grid), [0.0] * len(grid), [[] for _ in grid]
    for _ in range(draws):
        sample = [rng.randrange(len(days)) for _ in range(TEST_DAYS)]
        a = sum(movers[i] for i in sample)
        ks = [sum(c) for c in zip(*(flagged[i] for i in sample))]
        tps = [sum(c) for c in zip(*(hits[i] for i in sample))]
        for t, (k, tp) in enumerate(zip(ks, tps)):
            prec = tp / k if k else 0.0
            passed[t] += prec > MIN_PRECISION
            total[t] += score(prec, tp / a)
            precs[t].append(prec)
    return [dict(threshold=th, pass_prob=passed[t] / draws, mean_score=total[t] / draws,
                 p5_precision=sorted(precs[t])[int(0.05 * draws)]) for t, th in enumerate(grid)]


def choose_threshold(stats):
    ok = [s for s in stats if s['pass_prob'] >= PASS_PROB]
    return max(ok, key=lambda s: s['mean_score']) if ok else max(stats, key=lambda s: s['pass_prob'])


def pooled(rows, flags):
    tp = sum(r['y'] and f for r, f in zip(rows, flags))
    k, a = sum(flags), sum(r['y'] for r in rows)
    prec, rec = (tp / k if k else 0.0), tp / a
    return dict(flagged=k, precision=prec, recall=rec, score=score(prec, rec))


def template_flags(rows):
    """The rule in the original template predict.py: yesterday's range > 3% or implied daily sd > 2%."""
    out = []
    for r in rows:
        pc, hi, lo, vix = (num(r['info'][c]) for c in ('pclose', 'phi', 'plo', 'vix'))
        rng = (hi - lo) / pc if pc and hi and lo else 0
        out.append(rng > 0.03 or (vix or 0) / 100 / math.sqrt(252) > 0.02)
    return out


def evaluate(rows, features, draws):
    """Leave-one-month-out predictions, walk-forward log-loss and the 95%-safe threshold for one model."""
    p, weights = leave_one_month_out(rows, features)
    months = sorted(weights)
    res = dict(features=features, p=p, loss=log_loss(rows, p), weights=weights, walk_forward=walk_forward(rows, features),
               month_loss={m: log_loss([r for r in rows if r['month'] == m], [q for r, q in zip(rows, p) if r['month'] == m])
                           for m in months})
    res['threshold'] = choose_threshold(bootstrap(rows, p, GRID, draws))
    res['pooled'] = pooled(rows, [q > res['threshold']['threshold'] for q in p])
    return res


def summary(res):
    th, pl = res['threshold'], res['pooled']
    return ('log-loss %.4f  walk-fwd %.4f | p > %.3f: P(pass) %.3f, 5th-pct prec %.3f | out-of-sample prec %.3f rec %.3f score %.3f'
            % (res['loss'], res['walk_forward'], th['threshold'], th['pass_prob'], th['p5_precision'],
               pl['precision'], pl['recall'], pl['score']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default='log_own_w', help='comma-separated features of the model written to params.json')
    ap.add_argument('--draws', type=int, default=2000, help='bootstrap resamples of 41 days')
    ap.add_argument('--placebos', type=int, default=10, help='shuffled refits per candidate feature')
    ap.add_argument('--base', default='', help='comma-separated features already in the model; candidates are added on top')
    ap.add_argument('--skip-candidates', action='store_true', help='only fit and report the chosen model')
    a = ap.parse_args()
    chosen = [f for f in a.features.split(',') if f]
    base_feats = [f for f in a.base.split(',') if f]

    rows = load_rows()
    months = sorted({r['month'] for r in rows})
    print('clean training dates %d, rows %d, moved %.1f%%' % (len({r['date'] for r in rows}), len(rows),
                                                              100 * sum(r['y'] for r in rows) / len(rows)))
    flags = template_flags(rows)
    s, t = bootstrap(rows, [float(f) for f in flags], [0.5], a.draws)[0], pooled(rows, flags)
    print('template rule: precision %.3f recall %.3f score %.3f, P(precision > 0.60 on 41 days) %.3f'
          % (t['precision'], t['recall'], t['score'], s['pass_prob']))

    base = evaluate(rows, base_feats, a.draws)
    print('\nbase model (%s): %s' % (', '.join(['const'] + base_feats), summary(base)))
    if not a.skip_candidates:
        print('\ncandidate added to the base: change in log-loss | months better | vs best placebo | weight over folds | verdict')
        for feat, desc in CANDIDATES:
            if feat in base_feats:
                continue
            res = evaluate(rows, base_feats + [feat], a.draws)
            wins = sum(res['month_loss'][m] < base['month_loss'][m] for m in months)
            rng = random.Random(1)
            placebo = min(log_loss(rows, leave_one_month_out(shuffled(rows, feat, rng), base_feats + [feat])[0])
                          for _ in range(a.placebos))
            w = [fw[feat] for fw in res['weights'].values()]
            checks = [res['loss'] < base['loss'], wins >= 6, res['loss'] < placebo, min(w) > 0 or max(w) < 0]
            print('  %-10s %-36s %+.4f | %d/8 | %+.4f | %+.2f [%+.2f, %+.2f] | %s'
                  % (feat, desc, res['loss'] - base['loss'], wins, res['loss'] - placebo, sum(w) / len(w), min(w), max(w),
                     'KEEP' if all(checks) else 'drop (fails %s)' % ','.join(str(i + 1) for i, c in enumerate(checks) if not c)))
            print('             ' + summary(res))

    final = evaluate(rows, chosen, a.draws) if chosen else base
    p, th = final['p'], final['threshold']['threshold']
    print('\nchosen model (%s): %s' % (', '.join(['const'] + chosen), summary(final)))
    if chosen:
        wins = sum(final['month_loss'][m] < base['month_loss'][m] for m in months)
        print('  vs base: log-loss %+.4f, better in %d of 8 months' % (final['loss'] - base['loss'], wins))
    print('\n== chosen model (%s): out-of-sample detail at p > %.3f' % (', '.join(['const'] + chosen), th))
    print('  calibration   p range    rows  mean p  actual')
    for lo, hi in [(0, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1)]:
        b = [(r['y'], q) for r, q in zip(rows, p) if lo <= q < hi]
        if b:
            print('              %.1f-%.1f  %5d   %.3f   %.3f' % (lo, hi, len(b), sum(q for _, q in b) / len(b), sum(y for y, _ in b) / len(b)))
    print('  by month      moved  flagged  precision')
    for m in months:
        b = [(r['y'], q > th) for r, q in zip(rows, p) if r['month'] == m]
        k, tp = sum(f for _, f in b), sum(y and f for y, f in b)
        print('       %s  %.3f  %6d    %s' % (m, sum(y for y, _ in b) / len(b), k, '%.3f' % (tp / k) if k else '  -'))

    weights = fit(rows, chosen)
    params = dict(features=chosen, weights=weights, threshold=th,
                  validation=dict(out_of_sample_log_loss=final['loss'], walk_forward_log_loss=final['walk_forward'],
                                  pass_prob=final['threshold']['pass_prob'], p5_precision=final['threshold']['p5_precision'],
                                  mean_score=final['threshold']['mean_score'], pooled=final['pooled']))
    with open(os.path.join(HERE, 'params.json'), 'w') as f:
        json.dump(params, f, indent=1)
    print('\nwrote params.json: weights %s, threshold %.3f' % ({k: round(v, 4) for k, v in weights.items()}, th))


if __name__ == '__main__':
    main()
