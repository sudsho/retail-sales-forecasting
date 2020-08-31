"""Streamlit dashboard for retail-sales-forecasting.

Run:
    streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.load_data import load_walmart
from src.preprocess import filter_store_dept, to_weekly_series, fill_missing, to_prophet_frame
from src.holidays_us import all_holidays
from src import prophet_model
from src import sarima_model
from src.evaluate import mape, rmse, mae


st.set_page_config(page_title='Retail Sales Forecasting', layout='wide')
st.title('Retail Sales Forecasting')
st.write('Compare Prophet vs SARIMA on Walmart store sales.')


@st.cache(allow_output_mutation=True)
def get_data():
    return load_walmart()


df = get_data()

st.sidebar.header('Selection')
stores = sorted(df['Store'].unique())
store = st.sidebar.selectbox('Store', stores)
depts = sorted(df[df['Store'] == store]['Dept'].unique())
dept = st.sidebar.selectbox('Dept', depts)

model_type = st.sidebar.radio('Model', ['Prophet', 'SARIMA'])
horizon = st.sidebar.slider('Forecast horizon (weeks)', min_value=4, max_value=26, value=12, step=1)
seasonality_mode = st.sidebar.selectbox('Seasonality mode (Prophet)', ['additive', 'multiplicative'])

run = st.sidebar.button('Train + Forecast')

st.write('Selected store={}, dept={}, model={}, horizon={}'.format(store, dept, model_type, horizon))

sub = filter_store_dept(df, store, dept)
s = fill_missing(to_weekly_series(sub)['Weekly_Sales'])

fig = go.Figure()
fig.add_trace(go.Scatter(x=s.index, y=s.values, mode='lines', name='actual'))
fig.update_layout(title='Weekly Sales History', xaxis_title='Date', yaxis_title='Weekly Sales')
st.plotly_chart(fig, use_container_width=True)

def show_holdout_metrics(s, model_type, horizon, seasonality_mode):
    """Backtest on the last `horizon` weeks: train on the rest, predict, score."""
    if len(s) <= horizon + 8:
        st.warning('series too short for holdout')
        return
    train = s.iloc[:-horizon]
    test = s.iloc[-horizon:]
    if model_type == 'Prophet':
        years = list(range(train.index[0].year, train.index[-1].year + 3))
        hols = all_holidays(years)
        m, fcst = prophet_model.fit_predict(
            to_prophet_frame(train),
            horizon=horizon,
            seasonality_mode=seasonality_mode,
            holidays=hols,
        )
        pred = fcst['yhat'].values[-horizon:]
    else:
        res, fcst = sarima_model.fit_predict(train, horizon=horizon)
        pred = fcst['yhat'].values
    c1, c2, c3 = st.columns(3)
    c1.metric('MAPE %', '{:.2f}'.format(mape(test.values, pred)))
    c2.metric('RMSE',   '{:.0f}'.format(rmse(test.values, pred)))
    c3.metric('MAE',    '{:.0f}'.format(mae(test.values, pred)))


if run:
    st.info('Fitting {} ...'.format(model_type))
    show_holdout_metrics(s, model_type, horizon, seasonality_mode)
    if model_type == 'Prophet':
        years = list(range(s.index[0].year, s.index[-1].year + 3))
        hols = all_holidays(years)
        m, fcst = prophet_model.fit_predict(
            to_prophet_frame(s),
            horizon=horizon,
            seasonality_mode=seasonality_mode,
            holidays=hols,
        )
        fc_tail = fcst.tail(horizon)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=s.index, y=s.values, mode='lines', name='actual'))
        fig2.add_trace(go.Scatter(x=fc_tail['ds'], y=fc_tail['yhat'], mode='lines', name='forecast'))
        fig2.add_trace(go.Scatter(x=fc_tail['ds'], y=fc_tail['yhat_upper'], mode='lines', name='upper', line=dict(dash='dot')))
        fig2.add_trace(go.Scatter(x=fc_tail['ds'], y=fc_tail['yhat_lower'], mode='lines', name='lower', line=dict(dash='dot')))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        res, fcst = sarima_model.fit_predict(s, horizon=horizon)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=s.index, y=s.values, mode='lines', name='actual'))
        fig2.add_trace(go.Scatter(x=fcst.index, y=fcst['yhat'], mode='lines', name='forecast'))
        fig2.add_trace(go.Scatter(x=fcst.index, y=fcst['yhat_upper'], mode='lines', name='upper', line=dict(dash='dot')))
        fig2.add_trace(go.Scatter(x=fcst.index, y=fcst['yhat_lower'], mode='lines', name='lower', line=dict(dash='dot')))
        st.plotly_chart(fig2, use_container_width=True)
