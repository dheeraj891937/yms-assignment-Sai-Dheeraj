#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will move more than 2% from the previous close.

Interface (the evaluator calls exactly this, once per date):

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Writes <out-dir>/<YYYYMMDD>.predictions.csv with columns name,prediction, one row for every name in
that day's info file.

How it works: model.py turns the stock's options volatility, adjusted by how much the stock really
moved over the last two weeks, into a chance of touching +-2% today. The stock is flagged when that
chance is above the cut in params.json (fitted on training dates by train.py).

Only info files dated on or before --date are read. --user-historical-info is accepted but not used.
"""
import argparse
import csv
import json
import os
import sys

from model import day_features, predict_prob, read_info

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    names = [r['name'] for r in read_info(a.historical_info, a.date)]
    try:
        with open(os.path.join(HERE, 'params.json')) as f:
            params = json.load(f)
        feats = day_features(a.historical_info, a.date)
        preds = {n: feats.get(n) is not None and predict_prob(feats[n], params['weights']) > params['threshold']
                 for n in names}
    except Exception as e:  # never leave rows missing: a missing row is scored as wrong either way
        print('prediction failed (%s); predicting False for every stock' % e, file=sys.stderr)
        preds = {n: False for n in names}

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, a.date + '.predictions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'prediction'])
        w.writeheader()
        w.writerows(dict(name=n, prediction=preds[n]) for n in names)


if __name__ == '__main__':
    main()
