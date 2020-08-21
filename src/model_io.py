"""Save/load helpers for fitted models."""
import os
import joblib


def save(obj, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    joblib.dump(obj, path)
    return path


def load(path):
    return joblib.load(path)
