# retail-sales-forecasting

Forecasting weekly retail sales using Prophet and SARIMA, with a Streamlit dashboard
to compare the two models side-by-side.

## Problem

Retail demand is messy. Trend, weekly seasonality, yearly seasonality, holidays
(Thanksgiving, Christmas, Super Bowl, Labor Day), and store-level effects all
mix together. The goal here is to take historical weekly sales for a Walmart store
and produce a 12-week forecast with confidence intervals. Then let a user pick
either Prophet or SARIMA and see which one fits their store/department better.

## Dataset

Walmart Store Sales Forecasting (Kaggle).
- ~3 years of weekly sales for 45 stores, 99 departments.
- Features: Store, Dept, Date, Weekly_Sales, IsHoliday.
- We pull a small slice of it (a few stores, a few departments) so the repo stays
  small. See `data/README.md` for the kaggle link.

## Approach

- load + preprocess (resample to weekly, fill gaps, attach holidays)
- Prophet model with `seasonality_mode` tunable (additive/multiplicative)
- SARIMA via statsmodels: `(p,d,q) x (P,D,Q,52)`
- evaluate with rolling-origin CV: MAPE, RMSE, MAE
- Streamlit dashboard: pick store, pick dept, pick model, pick horizon, plot

## Setup

### conda (recommended for fbprophet)

fbprophet 0.7.x requires pystan, which has been a build pain on pip especially
on windows. Conda makes it easy:

```
conda create -n retailfc python=3.8
conda activate retailfc
conda install -c conda-forge fbprophet=0.7.1 pystan=2.19
pip install -r requirements.txt
```

### pip only (linux/mac mostly)

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If pystan compile fails on pip, fall back to conda. This bit me twice.

### Run the dashboard

```
streamlit run streamlit_app.py
```

## Status

WIP, more notes to come.
