# Model card: the final day-ahead model

One page on what the final model is, what it is for, what it was trained on, how well it does, and where it should not
be trusted. The reasoning and the tables behind it are in the [report](report.md) (section 2.7, and 2.9 for the test on
other days); the data are described in the [data card](data_card.md).

## What it is

A two-stage forecast of the RTM price of each 15-minute block of day D, made once the DAM results of day D are known
(`src/rtm_forecast/production.py`, `models.py`).

* **Stage 1.** A LightGBM classifier gives the probability that the block settles at the exchange cap (10000 INR/MWh).
* **Stage 2.** LightGBM quantile regressions, fitted on the blocks below the cap only, forecast the price at levels from
  0.05 to 0.975, on an arcsinh scale.
* **Point forecast.** The median of the mixture of the two stages: the cap with the probability of stage 1, and the
  below-cap distribution otherwise.
* **Intervals.** The 50 and 90 percent intervals come from the same mixture. A margin learned on the last 60 days
  (at least 14) corrects them, separately for four levels of how much the model expects the cap (called, likely,
  possible, unlikely).
* **Settings.** The LightGBM settings were chosen on the validation days of the 2025-26 window (`params.yaml`, section
  `production`). The seed is 0.
* **Saved form.** LightGBM text files and a manifest with the input columns, the settings, the last training day and a
  checksum for each file. Nothing is pickled, and a folder that was changed or is incomplete is refused on load.

## Intended use

* **For:** a day-ahead forecast of the RTM price with intervals, to look at next to the DAM price. I also use it to
  rank the blocks of a day for a flexible load (section 2.10 of the report, and the [Power BI report](dashboard.md)).
* **Not for:** placing bids or any trading decision. I did not model costs, bidding rules or the effect of an order on
  the price.
* **Not for:** another market, or a period in which the cap is used very differently from the periods below. I have no
  evidence for those.

## Training data

The 2025-26 window: 1 Nov 2025 to 31 Oct 2026, 365 days of 96 blocks, built from IEX RTM and DAM exports and the
Grid-India daily demand reports. The files are not in the repository, and I do not redistribute them. In the backtests the
model is refitted every day on all earlier days with a published price. For daily use it is fitted on all published
days and refitted the next day.

The inputs are the ones known when the forecast is made: the DAM price and volumes of day D, the RTM prices and bids
of earlier days, demand, wind and solar of earlier days only, and calendar and central government holiday inputs
(report, section 2.4). Tests change future values and check that no input moves.

## How well it does

Mean absolute error in INR/MWh. rMAE is the error divided by that of the same block yesterday.

| Period | Days | Final model | Same block yesterday | DAM price | Plain tuned LightGBM |
|---|---|---|---|---|---|
| 2025-26 test | 60 | 736.0 (rMAE 0.853) | 863.2 | 1060.6 | 800.1 |
| Holdout, 1 Mar to 31 Oct 2025 | 245 | 817.5 (rMAE 0.809) | 1011.1 | 981.1 | 840.0 |

* **Against yesterday's price.** 14.7 percent lower on the test days (p = 0.0021) and 19.1 percent lower on the holdout
  days (p < 0.0001), and lower in each of the 8 months of the holdout days.
* **Against other models.** Significantly better than the Phase 1 models and the plain tuned LightGBM on both periods. On
  the holdout days tuned CatBoost (825.0) is not significantly worse. The structure matters when the cap is common.
* **Later days.** 650.8 against 901.9 for yesterday's price on 22 days after the window (1 to 22 Nov 2026).
* **The cap.** F1 0.923 on the test days and 0.648 on the holdout days, where only 8.8 percent of the blocks are at the
  cap, against 46.6 percent on the test days.
* **Intervals.** On the test days the 90 percent interval holds 92.2 percent of the prices and the 50 percent interval
  71.5 percent. On the holdout days they hold 90.4 and 53.0 percent (231 days that have corrected intervals).

## Where the error is (slices)

* **By the cap.** On the test days the model's error on cap blocks is 237.4 (yesterday's price 383.2, LightGBM 416.9) and
  on the other blocks 1171.3, better than yesterday's price (1282.2) but not than LightGBM (1134.8). The gain is on the
  cap blocks.
* **By cap state.** On the test days the 90 percent interval holds 98.8 percent of the cap blocks but only 86.4 percent of
  the others. Where the model sees the cap as unlikely it holds 89.0 percent.
* **By month and part of the day.** The error is largest in April 2025 on the holdout days (1202.1) and smallest in October
  (605.5). It is largest in the evening hours, and the intervals are widest there (the pages of the
  [Power BI report](dashboard.md) show both).
* **By group of people.** None. The model forecasts a market price and uses no data about people.

## Limits

* The design was chosen after I had seen the 60 test days. The holdout test on 245 days answers that, with its own limits:
  the settings were chosen on days that come after it, and a plain tuned CatBoost model is nearly as good there.
* One market and one year of design. I would not claim it for a year with a different cap pattern.
* The 50 percent interval is too wide on the test days, and the 90 percent interval is too narrow below the cap. The cap
  probability is over-confident between 0.6 and 0.9.
* The demand figures change their definition in 2026 and have gaps in 2025. The intraday leads are not tied to the
  exchange's gate-closure times.
* The result is for buying and selling blocks as a price taker; a real load would gain less (section 2.10 of the report).

The full list is in [`LIMITATIONS_AND_FUTURE_SCOPE.md`](../LIMITATIONS_AND_FUTURE_SCOPE.md).

## How to reproduce it

`uv run rtm-forecast fit`, `calibrate` and `forecast --day YYYY-MM-DD` need the 2025-26 window table, which I build from
files I do not redistribute (see the README). The scores come from `scripts/benchmark_window.py`,
`scripts/benchmark_cap_aware.py`, `scripts/intervals_window.py` and `scripts/holdout_check.py`; the tests cover the model, the saved form and the intervals without the private data.
