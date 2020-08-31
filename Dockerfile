# fbprophet 0.7 needs gcc/g++ + a pystan compile.
# pip install fbprophet from scratch is fragile, so use conda-forge binary.
# miniconda image keeps the runtime container small enough.
FROM continuumio/miniconda3:4.8.2

WORKDIR /app

# system deps for pystan/fbprophet build
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# create env, install fbprophet via conda-forge (avoids the pystan pip pain)
RUN conda install -y -c conda-forge python=3.8 fbprophet=0.7.1 pystan=2.19 && \
    conda clean -afy

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
