# The Power BI report

The files are in [`powerbi/`](../powerbi/). Opening them needs Power BI Desktop on Windows; there is no link to a live
version, because the tables behind it hold prices per block, which I do not publish (see the
[README](../README.md#data)).

## Who it is for and what it answers

It is for a person who runs the forecast every day and wants to see, without code, whether it still behaves as it did
when I tested it, and what it is worth. It answers four questions, one page each:

1. **Overview.** How large is the error, and is it still below that of yesterday's price? How often is it better, and do
   the intervals cover what they promise?
2. **Where it errs.** Which models are best, and in which cap state and part of the day does the final model make its
   errors?
3. **Intervals.** Do the 50 and 90 percent intervals cover 50 and 90 percent of the prices, by month and by the
   model's view of the cap, and how wide are they by hour?
4. **Value in rupees.** What does a load that can move its use to k blocks of the day gain from each forecast, buying
   or selling? Section 2.10 of the [report](report.md) has the assumptions.

The slicers are the period (the 245 holdout days, or the 2025-26 folds: validation, test and earlier), the side (buy
or sell) and k, the number of blocks (4 to 48, default 16). The period slicer is on every page and keeps its
choice when you change page; the side and k are on the Value page.

## The data model

The report reads five tables that `uv run rtm-forecast export-bi` writes, and computes nothing that Python has not
computed first (the ranks inside each day come from Python, the errors and the cap flags too). The tables form a
star around one fact table.

```mermaid
flowchart LR
    D["dim_date<br/>date, month, weekday,<br/>holiday, complete_day"] --> F
    B["dim_block<br/>block, start time, hour,<br/>part of the day"] --> F
    M["dim_model<br/>model, name, family,<br/>sort order"] --> F
    C["dim_cap_state<br/>cap state, sort order"] --> F
    F["fact_forecast<br/>one row per day, block,<br/>model and period"]
```

* **Level of detail of the fact table:** one row for each day, block, model and period (404160 rows in all). It holds
  the price, the forecast, the absolute error, the 50 and 90 percent interval ends (final model only), whether the
  price and the forecast are at the cap, the cap state of the final model, and the rank of the forecast and of the price
  inside the day (from the lowest, and from the highest for selling).
* **Relationships:** four, each from the fact table to one dimension, one to many, filtering from the dimension to the fact table.
* **Measures, not calculated columns:** every figure on a page is a measure, so that it follows the slicers. The only
  columns computed in Python are those a measure cannot get cheaply: the ranks and the cap flags.

## The measures

| Measure | Formula | Level and filters |
|---|---|---|
| MAE | mean of the absolute error | the models, days and blocks that the slicers leave |
| MAE of same block yesterday | MAE with the model fixed to yesterday's price | ignores the model filter; keeps period, month, hour and cap state |
| rMAE vs yesterday | MAE divided by the MAE of yesterday's price | as MAE |
| Days scored, days better than yesterday | days with a score; days on which the mean absolute error of the day is below that of yesterday's price | one value per day |
| Coverage 50 and 90 percent | share of blocks with the price inside the interval | final model only; blocks with an interval |
| Width of 90 percent interval | mean of upper end minus lower end | final model only |
| Cap called right, cap called, cap happened | blocks where the price and the forecast are at the cap; where the forecast is; where the price is | as MAE |
| Cap F1 | 2 x called right / (called + happened) | as MAE; meaningful for the final model only, because only it forecasts the cap itself |
| Flat price | mean price of the days with all 96 blocks | complete days |
| Price of picked blocks | mean price of the k blocks ranked first by the forecast (last for selling) | complete days; the model and side slicers apply |
| Price with perfect foresight | the same with the k blocks ranked first by the price | complete days |
| Value captured | (flat - picked) / (flat - perfect foresight); the sign flips for selling | as above |
| Gain vs yesterday per MWh | price picked with yesterday's price minus price picked by the forecast (flipped for selling) | as above |
| Gain vs yesterday per day for 1 MW | the gain times k times 0.25 MWh | as above |

## Refreshing it

1. Run `uv run rtm-forecast export-bi --results <folder> --holdout <folder>`. It writes the tables to
   `data/processed/bi` and a small file, `flexible_load_check.csv`, with the same figures that the Value page shows.
2. Open `powerbi/RTM_Forecast.pbip` in Power BI Desktop. The path in the file is a placeholder.
3. Set the parameter `DataFolder` (Transform data, Edit parameters) to the full path of `data/processed/bi`.
4. Select Refresh.

The files `.pbi/localSettings.json` and the cache that Desktop writes next to the report are ignored by git, so no
data and no personal path can get into a commit.

## Pages

The four pages as one file, for reading without Power BI Desktop: [powerbi_report.pdf](figures/powerbi_report.pdf)
(holdout days, buying in 16 blocks).

![Overview, holdout days](figures/powerbi_overview.png)

![Where it errs, holdout days](figures/powerbi_errors.png)

![Intervals, holdout days](figures/powerbi_intervals.png)

![Value in rupees, holdout days, buying in 16 blocks](figures/powerbi_value.png)

## How I checked that it shows the same numbers as Python

I computed each figure again in Python from the exported table (or took it from the file `flexible_load_check.csv`) and
compared it with the page, on the holdout days unless it says otherwise.

| Figure | Python | Report |
|---|---|---|
| MAE of the final model | 817.46 | 817.5 |
| rMAE vs yesterday | 0.809 | 0.809 |
| Days better than yesterday | 169 of 245 (69.0 percent) | 169 of 245 (69.0 percent) |
| Coverage 50 and 90 percent (231 days) | 0.530 and 0.904 | 53.0 and 90.4 percent |
| Mean width of the 90 percent interval | 3155.8 | 3,156 |
| Cap F1, share of blocks at the cap | 0.648, 8.8 percent | 0.648, 8.8 percent |
| MAE of the other models, by name | 825.0, 840.0, 865.8, 877.9, 981.1, 1011.1, 1400.0 | the same |
| Buying, k = 16: flat price, perfect foresight, final model | 3630.2, 1596.8, 1793.5 | 3,630, 1,597, 1,794 |
| Buying, k = 16: share captured by the final model, yesterday's price | 90.3, 84.4 percent | 90.3, 84.4 percent |
| Buying, k = 16: gain over yesterday's price per MWh, per day for 1 MW | 120.3, about 481 INR | 120, 481 |
| Selling, k = 16: share captured by the final model, CatBoost, yesterday's price | 89.0, 89.5, 78.2 percent | the same |
| Selling, k = 16: gain over yesterday's price per MWh | 359.9 | 360 |
| Test days, buying, k = 16: flat, perfect foresight, final model, yesterday | 6320.5, 1859.9, 2019.9, 2097.8 | 6,321, 1,860, 2,020, 2,098 |
| Test days, overview: MAE, rMAE, days better than yesterday, cap F1, share at the cap | 736.0, 0.853, 44 of 60, 0.923, 46.6 percent | the same |
| Test days, MAE of each of the 15 models | 736.0 (final) to 1929.0 (last week) | the same, to one decimal |
| Test days, coverage 50 and 90 percent, width of the 90 percent interval | 71.5 and 92.2 percent, 2741.4 | 71.5 and 92.2 percent, 2,741 |
| Holdout, selling, k = 24: gain over yesterday's price per MWh, per day for 1 MW | 307.3, about 1,844 INR | 307, 1,844 |
| Holdout, selling, k = 24: share captured, final model, CatBoost, DAM price, yesterday's price, last week | 91.3, 91.1, 88.5, 79.8, 78.5 percent | the same |
| Holdout, selling, k = 32: perfect foresight, gain over yesterday's price per MWh, per day for 1 MW | 5738, 226.3, about 1,810 INR | 5,738, 226, 1,810 |
| Holdout, selling, k = 32: share captured, final model, CatBoost, LightGBM, DAM price, yesterday's price, last week | 92.0, 91.6, 92.1, 90.5, 81.3, 80.7 percent | the same |

PENDING-POWERBI update the table above after the report is refreshed.

Filters I tried: the period on the overview, error, interval and value pages for the holdout days, and on every page for the
test days; buy and sell; k = 16, and k = 24 and 32 for selling on the holdout days. I did not compare buying with k = 24 or 32
in Power BI. The bars by cap state on the interval page I compared by eye with the values of the report (table R8),
not figure by figure.

## What it does not do

* It shows scores, shares and mean prices only. It has no page with the price of a single block, and I would not add
  one without asking the exchange.
* The intervals and the cap F1 exist for the final model only. The pages that show them are filtered to that model.
* The selling side breaks ties between forecasts at the cap by the lower ends of the intervals. I chose that rule after
  I had seen the results (section 2.10 of the report), so the selling figures carry that choice.
