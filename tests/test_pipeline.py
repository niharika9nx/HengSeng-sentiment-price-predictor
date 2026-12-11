"""The whole program, as a user runs it."""
import pandas as pd
import pytest

import main
from src import ingestion
from src.mock_data import write_mock_data


@pytest.fixture
def isolated(cfg, monkeypatch):
    monkeypatch.setattr(main, "load_config", lambda mock=False, only=None: cfg)
    return cfg


def test_mock_run(isolated):
    assert main.main(["--mock"]) == 0
    s = pd.read_csv(isolated.reports_dir / "summary_table.csv")
    assert len(s) == 10 and s["predicted_price"].notna().all()
    html = (isolated.reports_dir / "sentiment_report.html").read_text(encoding="utf-8")
    assert "Sample data" in html and ">nan" not in html.lower() and "nan%" not in html.lower()
    assert (isolated.reports_dir / "overview.png").stat().st_size > 10_000


def test_skip_scrape_survives_no_text_at_all(isolated):
    write_mock_data(isolated)
    for t in isolated.tickers:
        ingestion.social_path(isolated, t).unlink()
        ingestion.news_path(isolated, t).unlink()
    assert main.main(["--skip-scrape", "--sentiment", "lexicon"]) == 0


def test_skip_scrape_without_cache_explains_itself(isolated, caplog):
    assert main.main(["--skip-scrape"]) == 1
    assert "No cached prices" in caplog.text
