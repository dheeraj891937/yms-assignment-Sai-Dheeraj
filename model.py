"""Features and the probability formula, used by both train.py and predict.py.

The more volatile a stock is, the more often it leaves the band (0.98, 1.02) x pclose. For a random
walk with daily standard deviation `sd`, the chance of touching +-2% during the day depends only on
2% / sd (touch_prob). `vix` gives an estimate of sd from the options market. We adjust it by how much
the stock really moved compared with what its options expected:

    sd_eff = sd_implied * exp(w_const + sum of w_x * x over the model's features x)
    p      = touch_prob(2% / sd_eff)

Candidate features (an info file dated D holds day D-1's high/low and D-1's session VIX):
    log_own    log(this stock's high-low range / the range its implied sd predicted), 0 = options were right
    log_rho    median of log_own over the 50 stocks: the market's realised/implied ratio
    log_mkt    log(median high-low range of the 50 stocks / 2%): the market's realised level
    *_w        the same, averaged over the info files of the last WINDOW_DAYS calendar days (two weeks)

Weights that are left out of the model count as 0.
"""
import csv
import datetime
import math
import os
import statistics

BAND = 0.02                              # the 2% band around the previous close
RANGE_PER_SD = math.sqrt(8 / math.pi)    # a random walk's expected high-low range, in daily sds (~1.6)
TRADING_DAYS = 252
LOG_CLIP = 1.5                           # cap |log ratio| so one wild day cannot dominate
WINDOW_DAYS = 14                         # calendar days in the two-week averages (about 10 trading days)


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def info_dates(hist_dir):
    return sorted(n[:8] for n in os.listdir(hist_dir) if n.endswith('_n50.info.csv'))


def read_info(hist_dir, date):
    with open(os.path.join(hist_dir, date + '_n50.info.csv'), newline='') as f:
        return list(csv.DictReader(f))


def implied_sd(row):
    """Option-implied daily sd as a fraction; falls back to the 30-day average when the day's value is blank."""
    vix = num(row['vix']) or num(row['vix_1m'])
    return vix / 100 / math.sqrt(TRADING_DAYS) if vix else None


def day_range(row):
    """The previous day's high-low range as a fraction of the close before it, or None if blank."""
    pc, hi, lo = num(row['pclose']), num(row['phi']), num(row['plo'])
    if not (pc and hi and lo) or hi < lo:
        return None
    return max(hi - lo, 1e-4 * pc) / pc


def clip_log(x):
    return max(-LOG_CLIP, min(LOG_CLIP, math.log(x)))


def file_ratios(rows):
    """For one info file: {name: log_own}, the market's log_rho and log_mkt (None where ranges are blank)."""
    own, ranges = {}, []
    for r in rows:
        rng, sd = day_range(r), implied_sd(r)
        if rng:
            ranges.append(rng)
            if sd:
                own[r['name']] = clip_log(rng / (RANGE_PER_SD * sd))
    rho = statistics.median(own.values()) if own else None
    mkt = clip_log(statistics.median(ranges) / BAND) if ranges else None
    return own, rho, mkt


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def day_features(hist_dir, date):
    """{name: feature dict, or None if the stock has no implied vol} for every stock in `date`'s
    info file. Reads only info files dated on or before `date`, from the last WINDOW_DAYS days."""
    rows = read_info(hist_dir, date)
    start = (datetime.datetime.strptime(date, '%Y%m%d') - datetime.timedelta(days=WINDOW_DAYS - 1)).strftime('%Y%m%d')
    earlier = [d for d in info_dates(hist_dir) if start <= d < date]
    files = [file_ratios(rows)] + [file_ratios(read_info(hist_dir, d)) for d in reversed(earlier)]  # newest first
    # yesterday's market values; if today's file has no ranges, the most recent file in the window that has them
    rho = next((f[1] for f in files if f[1] is not None), None)
    mkt = next((f[2] for f in files if f[2] is not None), None)
    rho_w, mkt_w = _mean(f[1] for f in files), _mean(f[2] for f in files)
    out = {}
    for r in rows:
        sd, name = implied_sd(r), r['name']
        if sd is None:
            out[name] = None
            continue
        own = files[0][0].get(name, rho)            # a stock without a range is assumed to move like the market
        own_w = _mean(f[0].get(name) for f in files)
        out[name] = dict(sd=sd, log_own=own or 0.0, log_rho=rho or 0.0, log_mkt=mkt or 0.0,
                         log_own_w=own_w if own_w is not None else (rho_w or 0.0),
                         log_rho_w=rho_w or 0.0, log_mkt_w=mkt_w or 0.0)
    return out


def _upper_tail(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


def _density(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def touch_prob(z):
    """P(a driftless random walk with daily sd 1 touches +z or -z during one day), by the method of
    images: 4 * sum_k (-1)^(k+1) * P(N(0,1) > (2k-1) z). About 63% at z = 1, 9% at z = 2."""
    if z < 0.05:
        return 1 - 1e-9
    p, k = 0.0, 1
    while (2 * k - 1) * z < 10:
        p += (-1) ** (k + 1) * 4 * _upper_tail((2 * k - 1) * z)
        k += 1
    return min(max(p, 1e-9), 1 - 1e-9)


def touch_slope(z):
    """d touch_prob / dz (negative: a band that is more sds away is touched less often)."""
    if z < 0.05:
        return 0.0
    s, k = 0.0, 1
    while (2 * k - 1) * z < 10:
        s -= (-1) ** (k + 1) * 4 * (2 * k - 1) * _density((2 * k - 1) * z)
        k += 1
    return s


def log_sd_shift(f, weights):
    return sum(w * (1.0 if name == 'const' else f[name]) for name, w in weights.items())


def predict_prob(f, weights):
    """Probability that the stock moves more than 2% today, given its features and the fitted weights."""
    return touch_prob(BAND / (f['sd'] * math.exp(log_sd_shift(f, weights))))
