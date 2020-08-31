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

## Setup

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
├── configs/default.yaml
├── data/train.csv, data/README.md
├── src/
│   ├── load_data.py, preprocess.py, holidays_us.py
│   ├── prophet_model.py, sarima_model.py
│   ├── evaluate.py, compare.py
│   ├── train.py, predict.py, model_io.py, config.py
├── tests/test_evaluate.py, test_preprocess.py, test_load_data.py, test_holidays.py
├── notebooks/eda.ipynb, results.ipynb
└── .github/workflows/test.yml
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
