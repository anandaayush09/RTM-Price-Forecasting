# RTM price forecast

Forecasting real-time market (RTM) electricity prices on the Indian Energy Exchange (IEX), one price for each
15-minute block of the day, from price, bid and demand data.

**In short** (mean absolute error in INR/MWh, lower is better): on 245 days that played no part in the design, the
day-ahead model has 813.6 against 1011.1 for the same block yesterday; on the 60 test days of 2025-26 it has 737.0
against 863.2; on 32 new days at the end of 2026, 652.0 against 825.9; and inside the day, with what is known at bid
time, 363.2 against 478.6 for the last known price. The details and their limits are
[below](#results-on-the-2025-26-window).

> The [report](docs/report.md) covers the data audit, the exploration, the check of Phase 1, the features, the
> comparison of models on the 2020-21 and 2025-26 data, and the engineering. The results on the 2025-26 window are
> scores and summary statistics; the exchange files and prices are not included (see [Data](#data)).

## Project stages

* **Phase 1 - Baseline.** My first notebook, from 2021. It forecasts one test day (19 Jan 2021) with a random forest and
  XGBoost on 111 days of 15-minute data. It is kept in [`original/`](original/) as it was, except that its
  Colab link now points to this repository. Its forecast and data files are exchange prices and are not included
  (see [Data](#data)).
* **Phase 2 - Extension.** This repository. I rebuilt the work as a data pipeline and a fair benchmark, and I
  turned the best forecast into a command line and an app.

## What I did in Phase 2

1. **Data pipeline and audit.** Typed loaders with contracts, a full 96-block grid per day, and a data-quality
   report for every run (`reports/`). The steps run through DVC (`dvc.yaml`, `params.yaml`).
2. **Exploration.** Daily and weekly profiles, the gap between the day-ahead (DAM) and real-time prices,
   seasonality, volatility and spikes, shown on the 2020-21 data (`notebooks/`).
3. **Check of Phase 1.** A faithful port with a test for every number the 2021 notebook printed, a rerun in a
   pinned 2020 environment (`repro2020/`), and each defect fixed on its own with its effect measured.
4. **Preprocessing and features.** Gap filling compared on hidden gaps, a variance-stabilising transform,
   holiday and calendar inputs, and only inputs that are known when the forecast is made, with tests that change
   future values and check that no input moves.
5. **Benchmark.** Naive forecasts, linear and statistical models, boosted trees, pretrained and neural time-series
   models, all on the same splits with rolling-origin evaluation, and significance tests (Diebold-Mariano, model
   confidence set).
6. **A forecast that knows the price cap.** Almost half of the blocks on the test days settle exactly at
   the exchange cap, so the final model first decides whether a block settles at the cap and then forecasts the
   price below it. Its prediction intervals are corrected with a margin learned on the days before.
7. **Engineering.** A package, a command line, an app, tests, continuous integration and a Docker image.

## The forecast tasks

* **Day ahead (main task).** Forecast the 96 RTM blocks of day D before bidding for its first block opens, at 22:45
  on day D - 1, using only what is out by then: the DAM results of day D, the RTM prices of D - 1 and earlier, and
  demand, wind and solar from two days back (the grid report on D - 1 is posted the next morning).
* **Intraday.** Forecast a block 1, 2, 4 or 8 blocks after the latest known RTM block. The auction clears two blocks
  at a time, so at bid time the first block of a session is 1 block ahead and the second 2.

Both tasks are scored on the same data: a 2025-26 window (1 Nov 2025 to 31 Oct 2026, 365 days, 35040 blocks)
with 268 training days, 30 validation days and 60 test days, plus five rolling folds of 30 days as a check. The
price cap is 10000 INR/MWh. The report also compares nine models on the 111 days of 2020-21, with 21 test days.

## Models compared

Naive forecasts (yesterday, last week, the DAM price, the latest known price), LEAR (lasso autoregressive model),
MSTL with exponential smoothing, LightGBM, CatBoost, the two Phase 1 models (random forest and XGBoost),
Chronos-Bolt and TimesFM (pretrained, no training on this data), N-HiTS and TFT (trained per fold), and the
two-stage cap-aware forecast with intervals (day ahead and intraday). The pretrained and neural models run in a GPU notebook
([`kaggle/`](kaggle/README.md)); everything else runs on a CPU.

## Results on the 2025-26 window

Mean absolute error in INR/MWh on the 60 test days (2 Sep to 31 Oct 2026), day ahead. rMAE is the error divided by
that of the same block yesterday. Almost half of these blocks (46.6 percent) settle at the cap.

| Forecast | MAE | rMAE |
|---|---|---|
| Final model (two-stage, cap-aware) | 737.0 | 0.854 |
| LightGBM | 803.4 | 0.931 |
| CatBoost | 820.4 | 0.950 |
| Same block yesterday | 863.2 | 1.000 |
| XGBoost (Phase 1) | 955.8 | 1.107 |
| Random forest (Phase 1) | 987.4 | 1.144 |
| DAM price | 1060.6 | 1.229 |

The final model is 14.6 percent below yesterday's price (p = 0.0031) and is the best in all five rolling folds. I
designed it after the plain models had not met my success criterion on these days, so the test days are not a clean
test for it.

To remove that doubt I wrote down a test plan ([`docs/holdout_protocol.md`](docs/holdout_protocol.md)), froze the
model and scored it once on 245 days that played no part in the design (1 Mar to 31 Oct 2025, only 8.8 percent of the
blocks at the cap). Its mean absolute error was 817.5 in that run.

**A correction in version 0.2.0.** Up to then the model used the demand, wind and solar of the day before, which the
grid operator posts after bidding has closed. All figures here now use the report of two days before. The effect is
small: 737.0 instead of 736.0 on the test days, and 813.6 on the 245 days, run again with only the inputs changed. There
it is 19.5 percent below yesterday's price (1011.1, p < 0.0001), below the DAM price (981.1) and below yesterday's price
in all 8 months. Tuned CatBoost is nearly as good there (824.7, not significantly worse), so the two-stage structure
matters mainly when the cap is common.

**Bid-time forecast inside the day.** Giving each block the lead it has when bidding for it opens, the final model's
error on the test days is 363.2, against 478.6 for the last known price.

**New days.** I fixed the rules before any score and then scored 23 Nov to 24 Dec 2026 once: the final model's error is
652.0 against 825.9 for yesterday's price (21.1 percent lower, p = 0.0029), which passes the test I had set
([`docs/forward_protocol.md`](docs/forward_protocol.md)). The report has all models, the intraday and interval results,
and the limits.

## How it fits together

```mermaid
flowchart TD
    A["IEX RTM and DAM exports<br/>Grid-India demand sheets<br/>holiday lists"] --> B["clean-window<br/>96-block grid, contracts,<br/>quality report"]
    B --> C["Features<br/>only what is known<br/>when the forecast is made"]
    C --> D["Benchmark on the same splits<br/>CPU models and the GPU notebook"]
    D --> E["Significance tests<br/>Diebold-Mariano,<br/>model confidence set"]
    C --> F["Cap-aware two-stage model<br/>with corrected intervals"]
    E --> G["Final model"]
    F --> G
    G --> H["fit and calibrate<br/>saved model files"]
    H --> I["forecast --day"]
    I --> J["csv per day<br/>and the app"]
    J -->|"prices published"| K["settle<br/>calibration table grows"]
    K --> H
```

## Repository layout

| Path | Contents |
|---|---|
| `src/rtm_forecast/` | the package: loaders, contracts, features, models, evaluation, significance tests, intervals, production fit, command line |
| `app/` | the Streamlit app |
| `sql/` | six SQL queries on the report tables, run by `scripts/run_sql.py` |
| `powerbi/` | the Power BI report (model and pages as text files, no data) |
| `config/`, `params.yaml` | holiday lists with their sources, all settings |
| `notebooks/` | executed notebooks: audit, exploration, Phase 1 check, preprocessing, model comparison |
| `scripts/` | the benchmark, significance, interval, model-card, final-model check and new-day check scripts (2020-21 and 2025-26), the SQL runner, and the checks of Phase 1 |
| `kaggle/` | the GPU notebook |
| `tests/` | the tests |
| `docs/` | the [report](docs/report.md), the [data card](docs/data_card.md), the [model card](docs/model_card.md), the [Power BI page](docs/dashboard.md) and the figures |
| `reports/` | data-quality reports (counts only) |
| `results/` | results on the 2020-21 data, and the records of the check of Phase 1 |
| `pipelines/`, `dvc.yaml`, `.dvc/` | the data pipeline for each data set |
| `.github/workflows/` | continuous integration and the release workflow |
| `original/`, `repro2020/` | Phase 1 as it was, and its rerun in the 2020 environment |
| `Dockerfile`, `docker-compose.yml` | the image for the command line and the app |
| `LICENSE`, `CITATION.cff` | the licence and how to cite this work |

## Getting started

```
uv sync
uv run pytest             # tests that need the price files are skipped without them
```

With the 2020-21 price file in `data/raw/price_data.csv` (not included, see [Data](#data)), `uv run dvc repro`
rebuilds the tables and the quality report, and the skipped tests and the notebooks in `notebooks/` run too.

## Forecasting a day

The final model is fitted on all published days, saved, and used for the next day. This needs the 2025-26 window
table, which is built from files that are not in this repository (see Data). Once it exists:

```
uv run rtm-forecast fit                       # fit on all published days
uv run rtm-forecast calibrate                 # once: forecasts of the last 60 days, used for the margins
uv run rtm-forecast forecast --day 2026-11-01 # point forecast and intervals, one csv per day
uv run rtm-forecast settle --day 2026-11-01   # on the next day, after its prices are published
uv run streamlit run app/streamlit_app.py     # the app: forecast of a day and the record of recent days
```

The app listens on this computer only. With Docker, the data folder is mounted and never copied into the image:

```
docker compose run --rm cli fit
docker compose up app                         # then open http://localhost:8501
```

## The forecast in rupees: a Power BI report

[`powerbi/`](powerbi/) holds a Power BI report that reads the forecasts of the 2025-26 window and of the 245 holdout
days. It has four pages: an overview, where the error is (by model, cap state and part of the day), the intervals,
and what a flexible load gains from the forecast. The load buys 1 MWh in each of its k cheapest blocks of the day,
as ranked by a forecast, and I compare that with a flat profile, with the best choice in hindsight and with the
choice made from yesterday's price. A seller does the same with the k dearest blocks. k and the side are slicers.

![Value page of the report, holdout days, buying in 16 blocks](docs/figures/powerbi_value.png)

All four pages are also in one file, for reading without Power BI Desktop:
[powerbi_report.pdf](docs/figures/powerbi_report.pdf) (holdout days, buying in 16 blocks).

On the holdout days a buyer who picks 16 blocks a day with the final model pays 1795.1 INR/MWh on average, against
3630.2 for a flat profile, 1913.8 with yesterday's price and 1596.8 with perfect foresight. The final model captures
90.2 percent of the possible saving, yesterday's price 84.4 percent. The report also shows that the final model is
not better than the other tuned models at this task: they pick blocks of almost the same price. Section 2.10 of the
[report](docs/report.md) gives the assumptions.

To open it, write the tables and point the report at them:

```
uv run rtm-forecast export-bi --results <forecasts of the window> --holdout <forecasts of the holdout days>
```

Then open `powerbi/RTM_Forecast.pbip` in Power BI Desktop (it runs on Windows only), set the parameter `DataFolder` to the
folder `data/processed/bi` (full path), and refresh. [`docs/dashboard.md`](docs/dashboard.md) lists the measures, the data
model and how I checked the pages against the Python figures. The tables hold prices per block, so they stay on your computer
(`data/processed/` is ignored by git); the report files hold no data. The pages show means and shares only.

## Data

The exchange files and the demand reports of 2025-26 are not included, and I do not redistribute them.
`docs/data_card.md` names the sources and describes what I did with them. The exchange's terms of use limit its
content to personal, non-commercial use and do not allow copying or distributing it without permission. The current
files therefore hold no price files and no result files with prices per block, from 2020-21 or from 2025-26; the saved
outputs of the notebooks still show a few sample rows of the 2020-21 data. They hold scores and summary statistics
computed from the prices, which I have not cleared with the exchange. I have not checked the terms of the other
sources. Read the terms of use of each source before you share a file or a table of prices.

## Citing

See [`CITATION.cff`](CITATION.cff).

## Limits

See [`LIMITATIONS_AND_FUTURE_SCOPE.md`](LIMITATIONS_AND_FUTURE_SCOPE.md).

## Licence

The code of Phase 2 is under the MIT licence, see [`LICENSE`](LICENSE). The data are not covered by it: see
`docs/data_card.md`. `original/` is my 2021 notebook, kept as it was; it is not part of what the licence covers.
