# Test on days I had not scored

This page was written and committed before any price after 22 Nov 2026 was used in a table, a forecast or a score. It
fixes what is tested and what each result will be called, so that the wording cannot be chosen afterwards.

The test days are not in the future. The exchange had published their prices before I wrote this, and the exchange
files I had downloaded for the check of 1 to 22 Nov also held 23 Nov, the first test day. I did not load that day into
a window table, forecast it or score it. What protects the test is that the model was designed before these days, that
the new input lag comes from the market timetable and not from a score, and that the code and settings are fixed by a
tag before anything is scored.

## Why

Version 0.2.0 changes the inputs of the final model: demand, wind, solar and net demand are now two days old,
because the report on the day before is not posted until after bidding has closed (see the
[data card](data_card.md)). I fixed that lag from the market timetable, not from a score. All days up to 22 Nov
2026 had already been scored with the old inputs, so none of them is new to me. None of the days from 23 Nov to 24 Dec
2026 has been scored, with either set of inputs.

## What is frozen

* **The model and its settings.** The two-stage cap-aware forecast with the inputs and settings of `params.yaml` at
  the commit tagged `forward-freeze`. The day-ahead task only. The one setting that moves is the end date of the window,
  so that the new days are loaded.
* **The scoring.** `scripts/new_days_check.py` at the same commit.
* **No tuning on the test days.** No setting, input, window length, threshold or code path changes after I have seen
  a score from them. If a loader cannot read a file, I fix the loader only and list the fix in the result.
* **The comparison forecasts.** The same block yesterday, the same block last week and the DAM price, on the same
  blocks.

## What is scored

* **Days.** 23 Nov to 24 Dec 2026, 32 days. Every day counts. A block without a published price is left out for every
  forecast.
* **Data.** Exchange prices and bids, and the Grid-India daily reports, downloaded again after the tag was on the server.
* **Method.** The daily loop of the command line: for each day from 1 Nov 2026 on, the model is fitted on the days
  before it, the day is forecast, and the day is added to the calibration table once its prices are known. The table
  starts with the backtest forecasts of the last 60 days up to 31 Oct 2026.
* **One run.** The test days are scored once.

## The one main question

Is the mean absolute error of the final model lower than that of the same block yesterday? The test is
Diebold-Mariano on the daily errors, one-sided, with the Harvey-Leybourne-Newbold correction, as in the report.

| Result | Called |
|---|---|
| Lower error, and p below 0.05 | passed |
| Lower error, p of 0.05 or more | inconclusive |
| Error not lower | failed |

Reported as secondary results, without a pass mark: the error against the DAM price, the share of published prices
inside the 50 and 90 percent intervals, the F1 of calling the cap and the share of blocks at the cap.

## What 32 days can show

A short period often cannot tell a real gain from luck. I resampled the daily differences of earlier days in blocks
of five days into periods of 32 days (`scripts/forward_power.py`), and counted how often p came out below 0.05:

| Daily differences taken from | Gain as it was | Half the gain |
|---|---|---|
| the 60 test days of the 2025-26 window, new inputs | 0.66 | 0.28 |
| the 245 days of the holdout run, old inputs | 0.94 | 0.41 |

So a result of "inconclusive" does not show that the gain is gone.

The test treats the days as independent. The correlation between the differences of one day and the next was 0.21 on
the 60 test days and -0.01 on the holdout days, and p-values that allow for it lead to the same conclusions.

The 22 days of 1 to 22 Nov 2026 are scored again with the new inputs and reported on their own. A figure for all 54
days together is secondary.

## Result

Run once, on 29 Dec 2026. **Passed.** From 23 Nov to 24 Dec the final model's mean absolute error was lower than that of
the same block yesterday (652.0 against 825.9 INR/MWh, 21.1 percent lower, p = 0.0029). It was lower on 21 of the 32
days.

| | 23 Nov to 24 Dec (the test) | 1 to 22 Nov | All 54 days |
|---|---|---|---|
| Days and blocks | 32 and 3072 | 22 and 2112 | 54 and 5184 |
| Final model, mean absolute error | 652.0 | 653.7 | 652.7 |
| Same block yesterday | 825.9 | 901.9 | 856.9 |
| DAM price | 886.3 | 893.7 | 889.3 |
| Same block last week | 1086.1 | 1386.5 | 1208.5 |
| p against yesterday | 0.0029 | 0.0061 | 0.0001 |
| Prices inside the 50 percent interval | 60.4 percent | 55.7 percent | 58.5 percent |
| Prices inside the 90 percent interval | 94.8 percent | 94.1 percent | 94.5 percent |
| Blocks at the cap | 26.0 percent | 7.3 percent | 18.4 percent |
| F1 of calling the cap | 0.878 | 0.764 | 0.858 |

Against the DAM price and against last week the p-values are below 0.0001 in all three columns. The 50 percent interval
is too wide. I added one check that the rules did not ask for: counting up to five days of correlation between the daily
differences, the p-value against yesterday on the test days stays at 0.005 or below.

**What differed from the plan.**

* The exchange files were downloaded on 28 and 29 Dec, except the DAM results of 23 Nov, the first test day. These come
  from a file I had downloaded on 23 Nov, before the tag. The daily reports of the 32 test days were downloaded after
  the tag was on the server.
* The first build of the table stopped, because my folder of daily reports also held older reports without the sheet
  that the loader reads. I pointed a copy of the settings at a folder with only the months of the window. Apart from
  this folder, the end date and the output files, the settings are the tagged ones. No code, model setting or value
  changed, and the new table equals the earlier ones up to 22 Nov.

**What this does not show.** It is one period of 32 days. I did not run the other learning models on it, so it does not
say whether a plain model would have done as well. The prices had already been published when I wrote the rules.
