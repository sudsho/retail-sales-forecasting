"""Tiny yaml config loader. Only depends on PyYAML."""
import os
import yaml


def load(path='configs/default.yaml'):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, 'r') as f:
        return yaml.safe_load(f)
