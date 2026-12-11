"""Run the sentiment pipeline end to end.

    python main.py --mock              sample data, no keys or network needed
    python main.py                     live: yfinance + Apify + Exa
    python main.py --skip-scrape       reuse cached data, no API calls
    python main.py --tickers 0700.HK   limit the run (a cheap first live test)
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from src import ingestion, model, processing, reporting, sentiment, technicals
from src.config_loader import load_api_keys, load_config
from src.mock_data import write_mock_data

log = logging.getLogger("pipeline")


class RedactSecrets(logging.Filter):
    """Last line of defence: blank out API keys if a client puts one in an error message."""

    def __init__(self, secrets):
        super().__init__()
        self.secrets = [s for s in secrets if s]

    def filter(self, record):
        message = record.getMessage()
        for s in self.secrets:
            message = message.replace(s, "***")
        record.msg, record.args = message, ()
        return True


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--mock", action="store_true", help="use generated sample data (offline)")
    source.add_argument("--skip-scrape", action="store_true", help="use cached files in data/raw_data")
    p.add_argument("--tickers", nargs="+", metavar="SYMBOL", help="only these tickers")
    p.add_argument("--sentiment", choices=["hf", "lexicon"],
                   help="override the scorer (default: settings.ini; lexicon with --mock)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    for handler in logging.getLogger().handlers:  # a level is not enough: model libraries reset it
        handler.addFilter(lambda record: not record.name.startswith("httpx"))
    for noisy in ("httpx", "httpcore", "apify_client", "yfinance", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    problems: list[str] = []
    try:
        cfg = load_config(mock=args.mock, only=args.tickers)
        log.info("Step 1/5  Ingestion")
        if args.mock:
            write_mock_data(cfg)
        elif not args.skip_scrape:
            keys = load_api_keys()
            for handler in logging.getLogger().handlers:
                handler.addFilter(RedactSecrets(keys.values()))
            problems += ingestion.run_ingestion(cfg, keys)
        prices, posts, news = ingestion.load_raw(cfg)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1

    log.info("Step 2/5  Align %d posts and %d articles to trading sessions", len(posts), len(news))
    posts = processing.align(cfg, posts, "timestamp", prices)
    news = processing.align(cfg, news, "published_date", prices, date_only=True)
    coverage = processing.source_coverage(cfg, posts)
    for row in coverage[coverage["capped"]].itertuples():
        problems.append(f"{row.ticker}: {row.source} hit its post limit; coverage is as short as "
                        f"{row.days_covered:.1f} of {cfg.lookback_days} days")

    engine = args.sentiment or ("lexicon" if args.mock else cfg.ini["sentiment"]["engine"])
    log.info("Step 3/5  Sentiment (%s)", engine)
    posts, news, engine = sentiment.score_all(cfg, posts, news, engine)
    daily = sentiment.daily_features(cfg, posts, news)

    log.info("Step 4/5  Technicals and n+1 targets")
    features = technicals.build_features(cfg, prices, daily)

    log.info("Step 5/5  Walk-forward validation, n+1 prediction, report")
    data = model.model_matrix(features)
    oos, metrics = model.evaluate(cfg, data)
    predictions = model.predict_next(cfg, data)
    to_log = predictions if args.mock else model.still_open(cfg, predictions, pd.Timestamp.now(tz="UTC"))
    if len(to_log) < len(predictions):
        problems.append("Some predictions are for a session that has already closed. They are shown, "
                        "but not added to the live track record")
    track_record = model.update_prediction_log(cfg.reports_dir / "prediction_log.csv", to_log, features)

    for name, frame in {"scored_posts": posts, "scored_news": news, "features": features,
                        "oos_predictions": oos}.items():
        frame.to_csv(cfg.processed_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(cfg.reports_dir / "validation_metrics.csv", index=False)

    summary = reporting.build_summary(cfg, features, posts, news, predictions, oos, coverage)
    reporting.write_reports(cfg, reporting.ReportInputs(summary, features, posts, news, metrics,
                                                        track_record, engine, problems))
    for p in problems:
        log.warning("%s", p)
    show = ["exchange", "ticker", "name", "current_price", "social_mentions", "sentiment_score",
            "sentiment_direction", "position", "predicted_price", "predicted_return_pct"]
    print("\n" + summary[show].to_string(index=False, float_format="{:,.2f}".format))
    print("\n" + metrics.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nReport: {cfg.reports_dir / 'sentiment_report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
