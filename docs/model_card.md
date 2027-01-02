# Model card: the final day-ahead model

One page on what the final model is, what it is for, what it was trained on, how well it does, and where it should not
be trusted. The reasoning and the tables behind it are in the [report](report.md) (section 2.7, and 2.9 for the test on
other days); the data are described in the [data card](data_card.md).

## What it is

A two-stage forecast of the RTM price of each 15-minute block of day D, made before bidding for day D opens
(`src/rtm_forecast/production.py`, `models.py`).

* **Stage 1.** A LightGBM classifier gives the probability that the block settles at the exchange cap (10000 INR/MWh).
* **Stage 2.** LightGBM quantile regressions, fitted on the blocks below the cap only, forecast the price at levels from
  0.05 to 0.975, on the raw price scale, which gave a lower error than the arcsinh transform on the validation days
  of the 2025-26 window (LightGBM at fixed parameters, three seeds).
* **Point forecast.** The median of the mixture of the two stages: the cap with the probability of stage 1, and the
  below-cap distribution otherwise.
* **Intervals.** The 50 and 90 percent intervals come from the same mixture. A margin learned on the last 60 days
  (at least 14) corrects them, separately for four levels of how much the model expects the cap (called, likely,
  possible, unlikely).
* **Settings.** The LightGBM settings were chosen on the validation days of the 2025-26 window (`params.yaml`, section
  `production`). The seed is 0 (the spread over seeds is below).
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

The inputs are the ones known at 22:45 on D - 1: the DAM price and volumes of day D, the RTM prices and bids of
earlier days, demand, wind and solar from two and seven days before, and calendar and central government holiday inputs
(report, section 2.11; [data card](data_card.md)). Tests change values that are not yet known and check that no input
moves.

## How well it does

Mean absolute error in INR/MWh. rMAE is the error divided by that of the same block yesterday.

| Period | Days | Final model | Same block yesterday | DAM price | Plain tuned LightGBM |
|---|---|---|---|---|---|
| 2025-26 test | 60 | 737.0 (rMAE 0.854) | 863.2 | 1060.6 | 803.4 |
| Holdout, 1 Mar to 31 Oct 2025 | 245 | 813.6 (rMAE 0.805) | 1011.1 | 981.1 | 835.8 |

The holdout figures are from a second run on days already scored once, after the demand lag was corrected; the one
planned run gave 817.5.

* **Against yesterday's price.** 14.6 percent lower on the test days (p = 0.0031) and 19.5 percent lower on the holdout
  days (p < 0.0001), and lower in each of the 8 months of the holdout days.
* **Against other models.** Significantly better than the Phase 1 models and the plain tuned LightGBM on both periods. On
  the holdout days tuned CatBoost (824.7) is not significantly worse. The structure matters when the cap is common.
* **New days.** On 23 Nov to 24 Dec 2026, scored once under rules fixed beforehand: 652.0 against 825.9 for yesterday's
  price (p = 0.0029) and 886.3 for the DAM price. F1 of the cap 0.878. The 90 percent interval held 94.8 percent of the
  prices and the 50 percent interval 60.4 percent.
* **The cap.** F1 0.923 on the test days and 0.653 on the holdout days, where only 8.8 percent of the blocks are at the
  cap, against 46.6 percent on the test days.
* **Intervals.** On the test days the 90 percent interval holds 92.6 percent of the prices and the 50 percent interval
  71.4 percent. On the holdout days they hold 90.3 and 52.9 percent (231 days that have corrected intervals).
* **Age.** On the test days a model fitted 7 days before the forecast day has an error of 748.9 and one fitted 30 days
  before 754.9, against 737.0 when refitted daily. Without the latest grid report the error is 769.1.

* **Random seed.** The other figures on this page use seed 0. Over seeds 0 to 4 the error is 738.2 on average (735.2 to
  741.5) on the test days and 813.7 (809.9 to 816.8) on the holdout days. The difference from yesterday's price (the
  model's error minus yesterday's) is -125.0 on average (-128.0 to -121.7) on the test days and -197.4 (-201.1 to
  -194.3) on the holdout days. The new days were not rerun with other seeds.

## Where the error is (slices)

* **By the cap.** On the test days the model's error on cap blocks is 240.2 (yesterday's price 383.2, LightGBM 428.6) and
  on the other blocks 1170.8, better than yesterday's price (1282.2) but not than LightGBM (1130.7). The gain is on the
  cap blocks.
* **By cap state.** On the test days the 90 percent interval holds 99.0 percent of the cap blocks but only 87.0 percent of
  the others. Where the model sees the cap as unlikely it holds 89.2 percent.
* **By month and part of the day.** The error is largest in April 2025 on the holdout days (1190.5) and smallest in October
  (603.0). On the holdout days it is largest in the evening (1281.3, against 549.1 in the solar hours), and the
  intervals are widest there. The 60 test days show the opposite: the error is larger in the morning (906.9) and the
  solar hours (862.5) than in the evening (637.8), and the intervals are widest around 08:00 and 16:00. So the hard part
  of the day is not fixed (the pages of the [Power BI report](dashboard.md) show both periods).
* **By group of people.** None. The model forecasts a market price and uses no data about people.

## Limits

* The design was chosen after I had seen the 60 test days. The holdout test on 245 days answers that, with its own limits:
  the settings were chosen on days that come after it, and a plain tuned CatBoost model is nearly as good there.
* One market and one year of design. I would not claim it for a year with a different cap pattern.
* The 50 percent interval is too wide on the test days, and the 90 percent interval is too narrow below the cap. The cap
  probability is over-confident between 0.6 and 0.9.
* The demand figures change their definition in 2026 and have gaps in 2025. The deadline for day-ahead inputs follows
  the timetable quoted in 2026; a shorter one was under discussion.
* The result is for buying and selling blocks as a price taker; a real load would gain less (section 2.10 of the report).

The full list is in [`LIMITATIONS_AND_FUTURE_SCOPE.md`](../LIMITATIONS_AND_FUTURE_SCOPE.md).

## How to reproduce it

`uv run rtm-forecast fit`, `calibrate` and `forecast --day YYYY-MM-DD` need the 2025-26 window table, which I build from
files I do not redistribute (see the README). The scores come from `scripts/benchmark_window.py`,
`scripts/benchmark_cap_aware.py`, `scripts/intervals_window.py`, `scripts/holdout_check.py` and
`scripts/seed_spread.py` (the spread over seeds); the tests cover the model, the saved form and the intervals without the private data.
