"""Streamlit dashboard for retail-sales-forecasting.

Run:
    streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.load_data import load_walmart
from src.preprocess import filter_store_dept, to_weekly_series, fill_missing


st.set_page_config(page_title='Retail Sales Forecasting', layout='wide')
st.title('Retail Sales Forecasting')
st.write('Compare Prophet vs SARIMA on Walmart store sales.')


@st.cache
def get_data():
    return load_walmart()


df = get_data()

st.sidebar.header('Selection')
stores = sorted(df['Store'].unique())
store = st.sidebar.selectbox('Store', stores)
depts = sorted(df[df['Store'] == store]['Dept'].unique())
dept = st.sidebar.selectbox('Dept', depts)

st.write('Selected store={}, dept={}'.format(store, dept))

sub = filter_store_dept(df, store, dept)
s = fill_missing(to_weekly_series(sub)['Weekly_Sales'])

fig = go.Figure()
fig.add_trace(go.Scatter(x=s.index, y=s.values, mode='lines', name='actual'))
fig.update_layout(title='Weekly Sales History', xaxis_title='Date', yaxis_title='Weekly Sales')
st.plotly_chart(fig, use_container_width=True)
