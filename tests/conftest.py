import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config_loader import load_config


@pytest.fixture
def cfg(tmp_path):
    """Real settings, but every file goes to a temporary folder."""
    return replace(load_config(mock=True), raw_dir=tmp_path, processed_dir=tmp_path, reports_dir=tmp_path)


@pytest.fixture
def ticker(cfg):
    return {t.symbol: t for t in cfg.tickers}.__getitem__
