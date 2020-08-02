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
  small. Full dataset link is in the README.

## Plan

- load + preprocess (resample to weekly, fill gaps, attach holidays)
- Prophet model with seasonality_mode tunable
- SARIMA via statsmodels
- evaluate with rolling-origin CV (MAPE, RMSE, MAE)
- Streamlit dashboard: pick store, pick dept, pick model, pick horizon, plot

## Status

WIP.
