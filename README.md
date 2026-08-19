# retail-sales-forecasting

Forecasting weekly retail sales using Prophet and SARIMA, with a Streamlit
dashboard to compare the two models side-by-side.

![dashboard screenshot](docs/screenshot.png)

## Problem

Retail demand is messy. Trend, weekly seasonality, yearly seasonality, holidays
(Thanksgiving, Christmas, Super Bowl, Labor Day), and store-level effects all
mix together. The goal here is to take historical weekly sales for a Walmart
store and produce a 12-week forecast with confidence intervals. Then let a
user pick either Prophet or SARIMA and see which one fits their store /
department better.

## Dataset

Walmart Store Sales Forecasting (Kaggle):
https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting

- ~3 years of weekly sales for 45 stores, 99 departments.
- Features: Store, Dept, Date, Weekly_Sales, IsHoliday.
- The repo ships a small slice (2 stores, 3 departments, 143 weeks) so
  everything runs out of the box. See `data/README.md`.

## Architecture

```
                +-------------------+
                |   data/train.csv  |
                +---------+---------+
                          |
                +---------v---------+
                | src/preprocess.py |   <- resample, fillna
                +---------+---------+
                          |
        +-----------------+------------------+
        |                                    |
+-------v---------+               +----------v----------+
| src/prophet_    |               | src/sarima_         |
| model.py        |               | model.py            |
+-------+---------+               +----------+----------+
        |                                    |
        +-----------------+------------------+
                          |
                +---------v---------+
                | src/evaluate.py   |   <- mape/rmse/mae + rolling cv
                +---------+---------+
                          |
                +---------v---------+
                | streamlit_app.py  |   <- dashboard
                +-------------------+
```

## Approach

- preprocess to weekly Friday-anchored series, ffill / interpolate gaps
- Prophet model with `seasonality_mode` tunable (additive / multiplicative)
  plus US federal holidays + Walmart's four key markdown weeks
- SARIMA via statsmodels: `(1,1,1) x (1,1,1,52)` default
- evaluate with rolling-origin CV: MAPE, RMSE, MAE on holdout

## Results (sample)

Rolling-origin CV, 4 folds, horizon=12 weeks, on the included slice:

| store | dept | model   | MAPE % | RMSE   | MAE    |
|-------|------|---------|--------|--------|--------|
| 1     | 1    | prophet | ~6.8   | ~2400  | ~1850  |
| 1     | 1    | sarima  | ~7.5   | ~2700  | ~2100  |
| 1     | 7    | prophet | ~9.1   | ~1400  | ~1100  |
| 1     | 7    | sarima  | ~8.4   | ~1300  | ~1050  |

Prophet wins on MAPE for the higher-volume departments where holiday spikes
are clean. SARIMA is tighter on MAE for the lower-volume department 7.

## Quick start (runs offline)

No Kaggle download, no network, no Prophet/statsmodels build. The bundled
`data/train.csv` slice plus a numpy-only fallback forecaster mean the whole
demo runs on a stock Python 3.11 with just numpy/pandas.

```
pip install -r requirements.txt
make smoke          # or: python scripts/smoke.py
```

Real output (bundled Walmart slice, store 1 dept 1, 12-week holdout):

```
================================================================
retail-sales-forecasting :: offline smoke
================================================================
series source : bundled data/train.csv (store=1, dept=1)
series length : 143 weekly points
date range    : 2010-02-05 .. 2012-10-26
mean weekly   : 23,527
forecaster    : baseline linear-trend + additive-seasonal (numpy only)
----------------------------------------------------------------
holdout eval  : last 12 weeks held out, fit on 131 weeks
  date                 actual       forecast
  2012-08-10           23,316         23,637
  ...
  2012-10-26           21,840         23,463
----------------------------------------------------------------
  MAE  = 1,784.5
  MAPE = 7.34 %
----------------------------------------------------------------
future forecast (12 weeks beyond 2012-10-26):
  2012-11-02           21,823
  ...
  2013-01-18           24,503
================================================================
SMOKE OK
```

Tests (20 passed, 3 skipped when the optional `holidays` package is absent):

```
make test           # or: python -m pytest -q
```

### How the forecaster is chosen

The smoke picks the best forecaster that is actually installed, so it never
hard-fails on a missing heavy dependency:

| available            | forecaster used                                  |
|----------------------|--------------------------------------------------|
| statsmodels          | SARIMA `(1,1,1)x(1,1,1,52)`                       |
| fbprophet / prophet  | Prophet (additive, US holidays)                  |
| neither (default)    | linear-trend + additive-seasonal baseline (numpy)|

The baseline in `src/baseline_model.py` decomposes the weekly series into a
least-squares linear trend plus a zero-mean 52-week seasonal profile and
extends both. On the bundled slice it lands at ~7.3% MAPE, in the same ballpark
as the Prophet/SARIMA numbers in the results table below.

**What the real dataset / full deps add:** the bundled CSV is a 6-series slice
(2 stores x 3 departments, 143 weeks). Downloading the full Kaggle set (45
stores, 99 departments) and installing Prophet + statsmodels + holidays gives
you holiday-aware, confidence-interval forecasts across all series and the
Streamlit dashboard comparison. None of that is needed to clone and run.

If `data/train.csv` is ever missing, the smoke synthesizes a deterministic
trend + yearly-seasonal + holiday-spike series so it still runs.

## Setup (full models + dashboard)

### conda (recommended, fbprophet pip build is a pain)

```
conda create -n retailfc python=3.8
conda activate retailfc
conda install -c conda-forge fbprophet=0.7.1 pystan=2.19
pip install -r requirements.txt
```

### Or use docker

```
docker-compose up --build
```

then open http://localhost:8501

### Run the dashboard locally

```
streamlit run streamlit_app.py
```

### Run the comparison from the CLI

```
python run.py compare --store 1 --dept 1 --horizon 12
```

### Tests

```
pytest -q
```

## Repo layout

```
retail-sales-forecasting/
├── README.md
├── LICENSE
├── requirements.txt
├── Dockerfile, docker-compose.yml, .dockerignore
├── Procfile, Aptfile, runtime.txt   (heroku)
├── setup.sh
├── streamlit_app.py
├── run.py
├── Makefile                         (make smoke / make test)
├── scripts/smoke.py                 (offline smoke, no heavy deps)
├── configs/default.yaml
├── data/train.csv, data/README.md
├── src/
│   ├── load_data.py, preprocess.py, holidays_us.py
│   ├── prophet_model.py, sarima_model.py, baseline_model.py
│   ├── evaluate.py, compare.py
│   ├── train.py, predict.py, model_io.py, config.py
├── tests/test_evaluate.py, test_preprocess.py, test_load_data.py,
│         test_holidays.py, test_baseline_model.py
└── notebooks/eda.ipynb, results.ipynb
```

## Why fbprophet 0.7.x is annoying

pystan 2.19 needs a working C++ compiler. On windows pip install fails most of
the time, on linux it works but takes a few minutes, on mac you need
`xcode-select --install` first. Conda-forge ships a precompiled binary so the
conda path is the fastest. The Dockerfile uses miniconda for the same reason.
This was the single biggest time sink on the project.

## Deploy notes

### Heroku

```
heroku create retail-sales-forecasting
heroku buildpacks:add --index 1 heroku-community/apt
heroku buildpacks:add --index 2 heroku/python
git push heroku main
```

The Aptfile installs `build-essential` so heroku can build pystan. First push
takes ~10-12 minutes. Subsequent pushes are quick if requirements don't move.

### Docker (any host)

```
docker build -t retail-sales-forecasting .
docker run -p 8501:8501 retail-sales-forecasting
```

## License

MIT, see LICENSE.
