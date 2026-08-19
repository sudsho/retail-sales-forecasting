.PHONY: smoke test install

# Offline smoke: builds the series, fits a forecaster, prints an n-step
# forecast + MAE/MAPE on a holdout. No network, no heavy optional deps.
smoke:
	python scripts/smoke.py

test:
	python -m pytest -q

install:
	pip install -r requirements.txt
