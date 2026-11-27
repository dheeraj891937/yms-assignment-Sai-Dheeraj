# Notes

## Idea

The question is whether a stock goes more than 2% away from yesterday's close at some point today.
Up or down does not matter, so this is really a question about how volatile the stock will be today.

The info files already contain a good guess for that: `vix`, the volatility priced in the stock's
options. `vix / 100 / sqrt(252)` is the expected size of one day's move (one standard deviation, `sd`).

If the price moves like a random walk with daily standard deviation `sd`, the chance that it touches
+2% or -2% during the day can be worked out with a formula (the reflection principle). Using only `vix`
and one fitted constant, this chance already matched the training data well. For example, the stocks
it gave about 46% really moved 46% of the time.

Options can be too high or too low for weeks at a time, so I adjust the options estimate with what
the stock has really done in the last two weeks:

- For each info file in the last 14 calendar days, take the stock's range `(phi - plo) / pclose` and
  divide it by the range its options expected (about 1.6 x `sd`). Take the log and average these.
- `sd_eff = sd x exp(0.027 + 0.287 x average)`. In other words, roughly 71% options and 29% recent
  real moves.
- `p` = the chance of touching +-2% when the daily standard deviation is `sd_eff`.

A stock is flagged when `p > 0.61`. The same cut is used for every day and every stock.

Everything comes from info files dated on or before the day being predicted. I did not use any outside
data. `user_historical_info.csv` is the unchanged template output and is not used. Only the Python
standard library is needed.

Files:

- `predict.py`: the file the grader runs
- `model.py`: the features and the probability formula, used by both training and prediction
- `train.py`: fits the two weights, checks the model, picks the cut and writes `params.json`
- `params.json`: the two weights and the cut
- `research/experiments.py`: later tests that did not make it into the model

## How I tuned it without the test dates

`train.py` only reads `data/`, never `evaluator/data/`.

I used the 68 training days with complete info files. The other 29 are blanked (the day before is a
test day), so I left them out.

To check a model I held out one month at a time: fit on 7 months, predict the 8th, keeping each day
together. I also ran a walk-forward check (fit on the earlier months, predict the next one).

A new feature was kept only if all four of these were true:

1. it improved log-loss on the held-out months overall,
2. it improved it in at least 6 of the 8 months,
3. it did better than 10 copies of itself shuffled at random,
4. its weight had the same sign in all 8 folds.

To choose the cut: precision over 41 test days jumps around a lot, because stocks on the same day
tend to move together. So I made 2,000 practice test sets by picking 41 training days at random (with
replacement), using the held-out predictions. Among the cuts where precision was above 0.60 in at
least 95% of these sets, I took the one with the best average score. Near the 0.60 bar the score
changes slowly, but failing the bar loses everything, so I chose safety.

Results on the held-out training months:

| Model | Precision above 0.60 in | Precision | Recall | Score |
|---|---|---|---|---|
| Template rule | 73% of practice sets | 0.627 | 0.461 | 0.759 |
| Options volatility only | 95% | 0.690 | 0.278 | 0.710 |
| Plus the two-week real/options ratio (final) | 95% | 0.690 | 0.312 | 0.728 |

The template scores higher here, but it would fail the precision bar too often.

Test dates (run once, after the model was final; nothing was changed afterwards): precision 0.622,
recall 0.279, score 0.690, PASS. Precision dropped from 0.69 to 0.62 because the test days are
calmer, as the README warns, but it stayed above 0.60.

## What did not work

- The stock's real/options ratio for yesterday only: better in just 5 of 8 months, and it added
  nothing once the two-week version was in.
- The same ratio for the whole market (yesterday or two weeks), and the market's typical range: these
  sometimes lowered log-loss, but not in enough months, and often did no better than shuffled copies.
- `vix_zscore`: within a day it is just a rescaled `vix` (R² = 1.000), so it adds nothing.
- A separate effect for each stock: the options already explain the differences between stocks, and
  the leftover effect flipped between the first and second half of the data.
- Volume, `vix / vix_1m` and weekday: no gain in early checks.
- After the test run I tried three more ideas, on training data only, and none passed: a free weight
  on `vix`, a 28-day window instead of 14 days, and fitting on the size of the move instead of
  True/False. The model was not changed.

Main weakness: with only 8 months of data I could not confirm any market-wide effect, so the model
flags too many stocks in calm months (June: 73 flags, 44% of them right on held-out data).
