"""Step 6: summary_table.csv, an interactive HTML report and a PNG overview."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape

import numpy as np
import pandas as pd

from .config_loader import Config
from .model import NAIVE
from .technicals import combined_signal, direction, suggest_position

BLUE, RED, GREY = "#257de0", "#dc3c3d", "#c2c2c2"  # bullish / bearish / neutral
ARROW = {"BULLISH": "▲", "BEARISH": "▼", "NEUTRAL": "●", "NO DATA": "–",
         "LONG": "▲", "SHORT": "▼", "UP": "▲", "DOWN": "▼"}


@dataclass
class ReportInputs:
    summary: pd.DataFrame
    features: pd.DataFrame
    posts: pd.DataFrame
    news: pd.DataFrame
    metrics: pd.DataFrame
    track_record: pd.DataFrame
    engine: str
    problems: list[str]


# --------------------------------------------------------------------- summary
def _recent(cfg: Config, frame: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    return frame[frame["timestamp_utc"] >= end - pd.Timedelta(days=cfg.lookback_days)]


def build_summary(cfg, features, posts, news, predictions, oos, coverage) -> pd.DataFrame:
    """One row per ticker, ranked inside each exchange.

    Sentiment here covers the whole lookback window, including posts made since the last
    close: it describes the mood right now. The model only uses per-session features."""
    stamps = pd.concat([posts["timestamp_utc"], news["timestamp_utc"]]).dropna()
    end = stamps.max() if len(stamps) else pd.Timestamp.now(tz="UTC")
    posts, news = _recent(cfg, posts, end), _recent(cfg, news, end)
    pos, rows = cfg.ini["position"], []
    for t in cfg.tickers:
        p, n = posts[posts["ticker"] == t.symbol], news[news["ticker"] == t.symbol]
        last = features[features["ticker"] == t.symbol].iloc[-1]
        pred = predictions[predictions["ticker"] == t.symbol].iloc[0]
        o, c = oos[oos["ticker"] == t.symbol], coverage[coverage["ticker"] == t.symbol]
        social = np.average(p["sentiment"], weights=p["weight"]) if len(p) else np.nan
        news_mean = n["sentiment"].mean() if len(n) else np.nan
        signal = combined_signal(pd.DataFrame({"social_sentiment_weighted": [social],
                                               "news_sentiment_mean": [news_mean]}),
                                 pos.getfloat("social_weight")).iloc[0]
        bull, bear = (p["sentiment"] > cfg.direction_threshold).sum(), (p["sentiment"] < -cfg.direction_threshold).sum()
        holders = p["holder_verified"].dropna().astype(bool)
        moved = o[o["target_return_next"] != 0]
        rows.append({
            "exchange": t.exchange.code, "ticker": t.symbol, "name": t.name, "currency": t.exchange.currency,
            "as_of": last["date"].date(), "current_price": last["close"], "return_1d_pct": 100 * last["return_1d"],
            "social_mentions": len(p), "mentions_capped": bool(c["capped"].any()),
            "est_posts_per_day": round(c["posts_per_day"].sum(), 1),
            "social_sentiment_weighted": social,
            "bullish_ratio": bull / (bull + bear) if bull + bear else np.nan,
            # Naver marks posters who really own the stock: a crude "crowd position" signal.
            "verified_holder_ratio": holders.mean() if len(holders) else np.nan,
            "news_count": len(n), "news_sentiment_mean": news_mean, "sentiment_score": signal,
            "sentiment_direction": direction(signal, cfg.direction_threshold),
            "position": suggest_position(signal, last["dist_to_resistance"], last["dist_to_support"],
                                         pos.getfloat("signal_threshold"), pos.getfloat("min_room")),
            "support": last["support"], "resistance": last["resistance"],
            "predicted_session": pred["expected_session"].date(), "predicted_price": pred["predicted_close"],
            "predicted_return_pct": 100 * pred["predicted_return"],
            "predicted_direction": pred["predicted_direction"],
            "oos_directional_accuracy": ((moved["predicted_return"] > 0) == (moved["target_return_next"] > 0)).mean(),
            "oos_mae_price": (o["predicted_close"] - o["target_close_next"]).abs().mean(),
        })
    df = pd.DataFrame(rows)
    g = df.groupby("exchange", sort=False)
    df.insert(1, "rank_mentions", g["social_mentions"].rank(ascending=False, method="min").astype(int))
    df.insert(2, "rank_sentiment", g["social_sentiment_weighted"].rank(
        ascending=False, method="min", na_option="bottom").astype(int))
    order = {e.code: i for i, e in enumerate(cfg.exchanges)}
    return (df.assign(_o=df["exchange"].map(order))
            .sort_values(["_o", "social_mentions", "social_sentiment_weighted"], ascending=[True, False, False])
            .drop(columns="_o").reset_index(drop=True))


# ----------------------------------------------------------------- HTML pieces
def price(x: float, currency: str) -> str:
    return "–" if pd.isna(x) else f"{x:,.0f}" if currency == "KRW" else f"{x:,.2f}"


def num(x: float, spec: str = "+.2f", suffix: str = "") -> str:
    return "–" if pd.isna(x) else format(x, spec) + suffix


def tag(word: str) -> str:
    css = {"▲": "up", "▼": "down"}.get(ARROW[word], "flat")
    return f'<span class="tag {css}">{ARROW[word]} {word.title()}</span>'


def bar_chart(rows: pd.DataFrame, column: str, title: str, diverging: bool) -> str:
    """Horizontal bars. Diverging bars grow left or right from a zero line."""
    rows = rows.sort_values(column, ascending=False, na_position="last")
    h, left, plot = 34, 138, 270
    top = rows[column].abs().max()
    top = 1.0 if pd.isna(top) or top == 0 else top
    zero = left + plot / 2 if diverging else left
    scale = (plot / 2 - 34 if diverging else plot - 44) / top
    out = [f'<line class="axis" x1="{zero}" x2="{zero}" y1="2" y2="{h * len(rows) - 2}"/>']
    for i, r in enumerate(rows.itertuples()):
        v, y = getattr(r, column), i * h + 8
        out.append(f'<text class="name" x="{left - 10}" y="{y + 13}" text-anchor="end">{escape(r.name)}</text>')
        if pd.isna(v):
            out.append(f'<text class="val" x="{zero + 6}" y="{y + 13}">no data</text>')
            continue
        w = max(abs(v) * scale, 1)
        label = num(v) if diverging else f"{v:,.0f}{'+' if r.mentions_capped else ''}"
        tip = f"{r.name} ({r.ticker}): {label}"
        if not diverging:
            tip += f" posts, about {r.est_posts_per_day:,.0f} per day"
        negative = diverging and v < 0
        out.append(f'<rect class="{"neg" if negative else "pos"}" x="{zero - w if negative else zero:.1f}" '
                   f'y="{y}" width="{w:.1f}" height="18" rx="3"/>')
        tx = zero - w - 6 if negative else zero + w + 6
        out.append(f'<text class="val" x="{tx:.1f}" y="{y + 13}" text-anchor="{"end" if negative else "start"}">{label}</text>')
        out.append(f'<rect class="hit" x="0" y="{i * h}" width="420" height="{h}" data-tip="{escape(tip)}"/>')
    return (f'<figure><figcaption>{escape(title)}</figcaption><svg viewBox="0 0 420 {h * len(rows)}" '
            f'role="img" aria-label="{escape(title)}">{"".join(out)}</svg></figure>')


def price_chart(bars: pd.DataFrame, s) -> str:
    """Closing prices with support and resistance, plus the predicted next close."""
    w, h, right, pad = 350, 140, 62, 14
    values = list(bars["close"]) + [s.support, s.resistance, s.predicted_price]
    low, high = min(values), max(values)
    x = lambda i: 6 + i * (w - right - 6) / len(bars)
    y = lambda v: h - pad - (v - low) * (h - 2 * pad) / ((high - low) or 1)
    pts = [(x(i), y(v)) for i, v in enumerate(bars["close"])]
    out = []
    px, py = x(len(bars)), y(s.predicted_price)
    out.append(f'<polyline class="line" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}"/>')
    for word, v, dy in (("R", s.resistance, -4), ("S", s.support, 12)):  # labels go on top of the line
        out.append(f'<line class="level" x1="6" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="val" x="6" y="{y(v) + dy:.1f}">{word} {price(v, s.currency)}</text>')
    out.append(f'<line class="forecast" x1="{pts[-1][0]:.1f}" y1="{pts[-1][1]:.1f}" x2="{px:.1f}" y2="{py:.1f}"/>'
               f'<circle class="dot" cx="{px:.1f}" cy="{py:.1f}" r="4.5"/>'
               f'<text class="val" x="{px + 8:.1f}" y="{py + 4:.1f}">{price(s.predicted_price, s.currency)}</text>')
    step = (w - right - 6) / len(bars)
    for i, r in enumerate(bars.itertuples()):
        tip = f"{r.date:%d %b}: close {price(r.close, s.currency)}, {r.social_mentions} posts"
        out.append(f'<rect class="hit" x="{x(i) - step / 2:.1f}" y="0" width="{step:.1f}" height="{h}" data-tip="{escape(tip)}"/>')
    tip = f"Predicted close for {s.predicted_session}: {price(s.predicted_price, s.currency)} ({num(s.predicted_return_pct, '+.2f', '%')})"
    out.append(f'<rect class="hit" x="{px - step / 2:.1f}" y="0" width="{right}" height="{h}" data-tip="{escape(tip)}"/>')
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(s.name)} closing price with '
            f'support, resistance and predicted next close">{"".join(out)}</svg>')


def evidence(s, posts: pd.DataFrame, news: pd.DataFrame) -> str:
    """The most-engaged post and latest headline. All of it is untrusted text: escape it."""
    out = []
    p = posts[posts["ticker"] == s.ticker].sort_values("weight", ascending=False).head(1)
    for r in p.itertuples():
        text = r.text.replace("\n", " ")
        out.append(f'<p><b>Top post</b> ({escape(r.source)}, {r.sentiment:+.2f}): '
                   f'{escape(text[:140])}{"…" if len(text) > 140 else ""}</p>')
    n = news[news["ticker"] == s.ticker].sort_values("timestamp_utc", ascending=False).head(1)
    for r in n.itertuples():
        title = escape(str(r.title)[:140])
        if isinstance(r.url, str) and r.url.startswith(("https://", "http://")):
            title = f'<a href="{escape(r.url, quote=True)}" rel="noopener noreferrer">{title}</a>'
        out.append(f"<p><b>Latest news</b> ({r.sentiment:+.2f}): {title}</p>")
    return "".join(out) or "<p>No posts or news in the window.</p>"


def table(headers: list[str], rows: list[list], css: str = "") -> str:
    """Cells are (sort value, html) pairs or plain strings."""
    head = "".join(f'<th><button type="button">{escape(h)}</button></th>' for h in headers)
    body = ""
    for row in rows:
        cells = [(c if isinstance(c, tuple) else (c, c)) for c in row]
        body += "<tr>" + "".join(f'<td data-v="{escape(str(v))}">{h}</td>' for v, h in cells) + "</tr>"
    return f'<div class="scroll"><table class="{css}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def exchange_section(cfg: Config, code: str, r: ReportInputs) -> str:
    rows = r.summary[r.summary["exchange"] == code]
    cells = []
    for s in rows.itertuples():
        cells.append([
            (s.ticker, f"<b>{escape(s.name)}</b><br><small>{s.ticker}</small>"),
            (s.current_price, price(s.current_price, s.currency)),
            (s.social_mentions, f"{s.social_mentions}{'+' if s.mentions_capped else ''}"),
            (s.social_sentiment_weighted, num(s.social_sentiment_weighted)),
            (s.news_sentiment_mean, num(s.news_sentiment_mean)),
            (s.sentiment_score, tag(s.sentiment_direction)),
            (s.position, tag(s.position)),
            (s.support, price(s.support, s.currency)), (s.resistance, price(s.resistance, s.currency)),
            (s.predicted_price, price(s.predicted_price, s.currency)),
            (s.predicted_return_pct, f"{ARROW[s.predicted_direction]} {num(s.predicted_return_pct, '+.2f', '%')}"),
            (s.oos_directional_accuracy, num(100 * s.oos_directional_accuracy, ".0f", "%")),
        ])
    cards = "".join(
        f'<article><h3>{escape(s.name)} <small>{s.ticker}</small></h3>'
        f'{price_chart(r.features[r.features["ticker"] == s.ticker], s)}{evidence(s, r.posts, r.news)}</article>'
        for s in rows.itertuples())
    first = rows.iloc[0]
    labels = ", ".join(x.label for x in next(e for e in cfg.exchanges if e.code == code).sources)
    return f"""<section><h2>{code}</h2>
<p class="sub">Last close {first['as_of']}. Prediction for the session of {first['predicted_session']}. Prices in {first['currency']}. Social sources: {escape(labels)}.</p>
<div class="pair">{bar_chart(rows, "social_mentions", f"Social mentions, last {cfg.lookback_days} days", False)}
{bar_chart(rows, "social_sentiment_weighted", "Engagement-weighted social sentiment (−1 to +1)", True)}</div>
{table(["Asset", "Price", "Mentions", "Social", "News", "Sentiment", "Position", "Support", "Resistance", "Predicted", "Change", "OOS hits"], cells, "sortable")}
<div class="cards">{cards}</div></section>"""


def verdict(metrics: pd.DataFrame) -> str:
    """State plainly whether the model beat doing nothing."""
    m, naive = metrics.iloc[0], metrics[metrics["model"] == NAIVE].iloc[0]
    better = m["mae_pct"] < naive["mae_pct"]
    sure = m["da_low"] > 0.5 or m["da_high"] < 0.5
    return (f"The model's average error was {m['mae_pct']:.2f} percentage points, against {naive['mae_pct']:.2f} for "
            f"assuming the price stays the same, so it did {'better' if better else 'no better'} than that baseline. "
            f"It called the direction correctly {m['directional_accuracy']:.0%} of the time over {m['n']:.0f} predictions "
            f"(95% interval {m['da_low']:.0%} to {m['da_high']:.0%}), which is "
            f"{'distinguishable' if sure else 'not distinguishable'} from a coin flip.")


CSS = """
:root{color-scheme:light dark;--page:#f9f9f9;--card:#fff;--ink:#191919;--dim:#666;--line:#e7e7e7;--axis:#c2c2c2;--pos:#257de0;--neg:#dc3c3d;--warn:#fff4d6}
@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;--ink:#efefef;--dim:#9c9c9c;--line:#303030;--axis:#474747;--pos:#338ced;--neg:#eb6263;--warn:#3a2f10}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:auto;padding:28px 20px 60px}h1{font-size:26px;margin:0}h2{font-size:21px;margin:44px 0 2px}h3{font-size:15px;margin:0 0 6px}
small,.sub{color:var(--dim)}small{font-weight:400}.sub{margin:2px 0 14px}a{color:var(--pos)}
.note{background:var(--warn);border-radius:8px;padding:10px 14px;margin:14px 0}.note ul{margin:4px 0;padding-left:20px}
.pair,.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:14px}
figure,article,.scroll{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:0 0 14px}
article{margin:0}article p{margin:6px 0 0;font-size:13px;overflow-wrap:anywhere}figcaption{font-weight:600;margin-bottom:10px}svg{width:100%;height:auto;display:block}
.scroll{overflow-x:auto;padding:4px 8px}table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:9px 8px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}th:first-child,td:first-child{text-align:left}tr:last-child td{border:0}
th button{all:unset;cursor:default;color:var(--dim);font-weight:600}.sortable th button{cursor:pointer}th button:focus-visible{outline:2px solid var(--pos)}
.tag.up{color:var(--pos)}.tag.down{color:var(--neg)}.tag.flat{color:var(--dim)}
text{font-size:12px;fill:var(--dim);paint-order:stroke;stroke:var(--card);stroke-width:4px;stroke-linejoin:round}text.name{fill:var(--ink)}.pos{fill:var(--pos)}.neg{fill:var(--neg)}.axis{stroke:var(--axis)}
.line{fill:none;stroke:var(--pos);stroke-width:2;stroke-linejoin:round}.level{stroke:var(--axis)}.forecast{stroke:var(--pos);stroke-width:2;stroke-dasharray:3 3}
.dot{fill:var(--card);stroke:var(--pos);stroke-width:2}.hit{fill:transparent}.hit:hover{fill:var(--ink);fill-opacity:.05}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--page);padding:5px 9px;border-radius:6px;font-size:12.5px;display:none;max-width:280px;z-index:9}
"""
JS = """
const tip=document.getElementById('tip');
document.addEventListener('pointermove',e=>{const t=e.target.closest('[data-tip]');if(!t){tip.style.display='none';return}
 tip.textContent=t.dataset.tip;tip.style.display='block';
 tip.style.left=Math.min(e.clientX+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(e.clientY+16)+'px'});
document.querySelectorAll('table.sortable').forEach(tb=>tb.querySelectorAll('th').forEach((th,i)=>{let dir=-1;
 th.firstChild.addEventListener('click',()=>{const b=tb.tBodies[0];
  const val=r=>{const v=r.cells[i].dataset.v,n=parseFloat(v);return i&&!isNaN(n)?n:v};
  [...b.rows].sort((x,y)=>{const a=val(x),c=val(y);return(a>c?1:a<c?-1:0)*dir}).forEach(r=>b.append(r));dir=-dir})}));
"""


def render_html(cfg: Config, r: ReportInputs) -> str:
    notes = ""
    if cfg.mock:
        notes += ('<div class="note"><b>Sample data.</b> Prices, posts and news on this page are generated by '
                  "<code>--mock</code>. They are not real market data, and the scores say nothing about real skill.</div>")
    if r.problems:
        notes += ('<div class="note"><b>Data gaps in this run</b><ul>'
                  + "".join(f"<li>{escape(p)}</li>" for p in r.problems) + "</ul></div>")

    metric_rows = [[escape(m.model), f"{m.n:.0f}", num(m.mae_pct, ".2f"), num(m.rmse_pct, ".2f"),
                    num(100 * m.directional_accuracy, ".0f", "%"),
                    f"{num(100 * m.da_low, '.0f')}–{num(100 * m.da_high, '.0f')}%"] for m in r.metrics.itertuples()]
    settled = r.track_record[r.track_record["actual_close"].notna()]
    if settled.empty:
        record = ("<p>No live prediction has reached its outcome yet. Run the pipeline again after the next close, "
                  "and the actual prices are filled in here and in <code>prediction_log.csv</code>.</p>")
    else:
        hits = settled["direction_correct"].astype(str).eq("True")
        record = (f"<p>{int(hits.sum())} of {len(settled)} directions correct.</p>" + table(
            ["Ticker", "Predicted on", "Outcome on", "Predicted", "Actual", "Direction"],
            [[s.ticker, f"{s.as_of:%Y-%m-%d}", f"{s.actual_session:%Y-%m-%d}", f"{float(s.predicted_close):,.2f}",
              f"{float(s.actual_close):,.2f}", "✓ Correct" if str(s.direction_correct) == "True" else "✗ Wrong"]
             for s in settled.sort_values("as_of", ascending=False).itertuples()]))
    sections = "".join(exchange_section(cfg, e.code, r) for e in cfg.exchanges)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HKEX and KRX sentiment report</title><style>{CSS}</style></head><body><main>
<h1>HKEX and KRX sentiment report</h1>
<p class="sub">Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC from {len(r.posts):,} posts and {len(r.news):,} articles. Sentiment model: {escape(r.engine)}.</p>
{notes}{sections}
<section><h2>Out-of-sample validation</h2><p>{verdict(r.metrics)}</p>
{table(["Model", "Predictions", "MAE (pp)", "RMSE (pp)", "Direction", "95% interval"], metric_rows)}
<p class="sub">Walk-forward: the model is refitted before each test session, using only outcomes known by then. Errors are in percentage points of next-day return. Stocks move together, so the true uncertainty is wider than the interval shown.</p></section>
<section><h2>Live track record</h2>{record}</section>
<section><h2>How to read this</h2><ul>
<li><b>Mentions</b>: a “+” means the source returned only its newest posts, so the real number is higher. Hover for the estimated daily rate.</li>
<li><b>Sentiment</b> blends social ({cfg.ini['position']['social_weight']}) with news. Posts with more likes, shares, views and followers count more.</li>
<li><b>Position</b> is a rule, not the model: Long if sentiment is bullish and the price is not already at resistance; Short is the opposite. It can disagree with the predicted change.</li>
<li><b>Support and resistance</b> are the lowest low and highest high of the last {cfg.rolling_window} sessions.</li>
<li>This is a research exercise, not investment advice.</li></ul></section>
</main><div id="tip" role="tooltip"></div><script>{JS}</script></body></html>"""


def render_png(cfg: Config, summary: pd.DataFrame, path) -> None:
    """Static overview for the README or a chat message."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    codes = [e.code for e in cfg.exchanges]
    fig, axes = plt.subplots(len(codes), 3, figsize=(14, 3.4 * len(codes)), squeeze=False)
    for row, code in zip(axes, codes):
        d = summary[summary["exchange"] == code].iloc[::-1]
        for ax, col, title in ((row[0], "social_mentions", f"{code}: social mentions"),
                               (row[1], "social_sentiment_weighted", f"{code}: weighted sentiment"),
                               (row[2], "predicted_return_pct", f"{code}: predicted next-day change, %")):
            v = d[col].fillna(0)
            signed = col != "social_mentions"
            bars = ax.barh(d["name"], v, height=0.55, color=[RED if signed and x < 0 else BLUE for x in v])
            labels = [num(x) if signed else f"{x:.0f}{'+' if c else ''}" for x, c in zip(d[col], d["mentions_capped"])]
            ax.bar_label(bars, labels, padding=4, fontsize=9, color="#191919")
            ax.axvline(0, color=GREY, lw=1)
            ax.margins(x=0.2)
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9)
            ax.set_xticks([])
    if cfg.mock:
        fig.suptitle("SAMPLE DATA (--mock), not real market data", color=RED, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_reports(cfg: Config, r: ReportInputs) -> None:
    r.summary.round(4).to_csv(cfg.reports_dir / "summary_table.csv", index=False)
    (cfg.reports_dir / "sentiment_report.html").write_text(render_html(cfg, r), encoding="utf-8")
    render_png(cfg, r.summary, cfg.reports_dir / "overview.png")
