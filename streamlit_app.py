"""Streamlit dashboard for retail-sales-forecasting.

Run:
    streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd

from src.load_data import load_walmart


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
