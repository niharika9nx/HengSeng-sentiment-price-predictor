# HKEX and KRX sentiment price predictor

Collects social posts and news for ten Hong Kong and Korean stocks, scores their sentiment, and predicts each stock's next daily close (n+1). It checks those predictions with walk-forward validation and against real outcomes as they arrive.

![Overview of a sample run](reports/mock/overview.png)

*Sample output from `--mock`. The data is generated, not real.*

## Quick start

Tested on Python 3.13, Windows 11.

```powershell
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python main.py --mock           # offline, no keys needed
```

Open `reports/mock/sentiment_report.html`.

### Live run

1. Copy `.env.example` to `.env` and fill in both keys:
   ```
   APIFY_TOKEN=...
   EXA_API_KEY=...
   ```
2. Test one ticker first, because actors bill per result: `python main.py --tickers 0700.HK`
3. Run everything: `python main.py`
4. Rebuild the report from cached data, with no API calls: `python main.py --skip-scrape`
5. Run again after the next close. The report then compares the earlier predictions with the actual prices.

| Option | Effect |
|---|---|
| `--mock` | Generated sample data, written to separate `mock/` folders |
| `--skip-scrape` | Use the files already in `data/raw_data/` |
| `--tickers A B` | Limit the run to some tickers |
| `--sentiment hf\|lexicon` | Choose the sentiment scorer |

The first live run downloads the sentiment model (about 1.1 GB).

## Data sources

| Exchange | Source | Apify actor |
|---|---|---|
| HKEX | LIHKG | `claude_code_reviewer/lihkg-scraper-en` |
| HKEX | Telegram | `automation-lab/telegram-scraper` |
| KRX | Naver Finance boards (종목토론실) | `hgservices/naver-stock-discussion-scraper` |
| KRX | Telegram | `automation-lab/telegram-scraper` |
| Both | News | Exa search |
| Both | Daily prices | Yahoo Finance through `yfinance` |

Actors, channels, keywords and limits are all in `settings.ini`. With the default limits and the prices listed in December 2026, a full ten-ticker run should cost at most about $4 in Apify credits, most of it for Naver posts. Each actor run also has a hard cap (`max_charge_usd_per_run`).

## How it works

```
main.py
  1  src/ingestion.py    fetch and cache prices, posts, news   (src/mock_data.py with --mock)
  2  src/processing.py   UTC, then exchange time, then trading session
  3  src/sentiment.py    score text, weight by engagement, aggregate per day
  4  src/technicals.py   join price bars, support/resistance, position, n+1 targets
  5  src/model.py        walk-forward validation, live prediction, track record
     src/reporting.py    CSV, HTML and PNG
```

- **Sentiment:** `cardiffnlp/twitter-xlm-roberta-base-sentiment` handles Chinese, Korean and English. The score is P(positive) − P(negative). If the model cannot load, a small word list is used and the report says so.
- **Engagement weight:** `1 + log1p(likes + 2*reposts + 0.01*views + 0.001*followers)`. Fields a source does not publish count as 0.
- **Model:** Ridge regression on next-day return, trained on all ten tickers together. Predicted price = close × (1 + predicted return).
- **Position:** a transparent rule, separate from the model. Long needs bullish sentiment and at least 1% of room below resistance. Short is the mirror image.

## How look-ahead bias is prevented

| Risk | Handling |
|---|---|
| Post published after the close | Moved to the next session (16:00 Hong Kong, 15:30 Seoul) |
| Weekends and holidays | Sessions come from the actual price bars, so closures need no calendar |
| News with a date but no time | Treated as published at the end of that day |
| Posts made after the latest close | Marked `pending` and left out of the model until that session has closed |
| Today's unfinished price bar | Dropped until 30 minutes after the close |
| Training on outcomes not yet known | A training row is used only if its target date is before the test session |
| One day's tickers split between train and test | `TimeSeriesSplit` runs on dates, not rows |
| Filling gaps with averages that include the future | Gaps are filled with fixed neutral values |

The tests check this directly. One changes all future prices and posts and confirms that past features stay identical. Another plants a signal and confirms that the model finds it, and a third confirms that it finds nothing in noise.

## Validation

The model is refitted before each of the last 10 sessions and predicts all ten tickers, giving 100 out-of-sample predictions. The report compares MAE, RMSE and directional accuracy with two baselines: "price unchanged" and the same model without sentiment.

`reports/prediction_log.csv` is the stricter test. It stores each live prediction before the outcome exists, then fills in the actual price on a later run.

## Outputs

| File | Content |
|---|---|
| `reports/sentiment_report.html` | Visual report, ranked by mentions, sortable by any column |
| `reports/summary_table.csv` | One row per ticker, with both rankings |
| `reports/validation_metrics.csv` | Out-of-sample scores and baselines |
| `reports/prediction_log.csv` | Live predictions and their outcomes |
| `data/processed_data/` | Scored text, daily features, out-of-sample predictions |

## Limitations

- **Very little data.** Ten days of text gives about seven sessions per ticker. That is enough to test the pipeline, not to prove that sentiment predicts prices.
- **Busy boards are cut short.** Naver returns the newest posts first and bills for each one, so 150 Samsung posts may cover only hours. The report marks affected counts with "+" and estimates a daily rate. Posts accumulate in the cache, so regular runs improve coverage.
- **Engagement is measured when scraped**, not when the post was made. In the backtest, the weights therefore contain some later information.
- **Slang and sarcasm** are sometimes misread. On 20 hand-written finance sentences the model got 16 right, and its misses were near neutral rather than reversed.
- **LIHKG search returns thread titles only**, and does not provide views or author followers.

This is a research exercise, not investment advice.

## Tests

```powershell
python -m pytest
```
