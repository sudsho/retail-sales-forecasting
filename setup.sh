#!/usr/bin/env bash
# Quick setup for the streamlit app. Conda recommended for fbprophet.
set -e

if command -v conda >/dev/null 2>&1; then
    echo "conda detected, using conda env"
    conda env list | grep retailfc >/dev/null || conda create -y -n retailfc python=3.8
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate retailfc
    conda install -y -c conda-forge fbprophet=0.7.1 pystan=2.19
    pip install -r requirements.txt
else
    echo "no conda, falling back to venv. fbprophet pip build can fail."
    python -m venv .venv
    # shellcheck disable=SC1091
    source .venv/bin/activate
    pip install --upgrade pip wheel
    pip install -r requirements.txt
fi

echo "setup done. run: streamlit run streamlit_app.py"
