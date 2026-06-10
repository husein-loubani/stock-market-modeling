"""
dataset.py
----------
Download, cache, load, audit, and split the daily stock panel.

Data flows: yfinance -> per-ticker CSVs in data/raw -> one long panel
(date, ticker, OHLCV, returns) used by every task.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stock_models.config import SPLIT_DATE, START_DATE, TICKERS


# ── Download and cache ───────────────────────────────────────────────────────

def download_data(raw_dir: str | Path, force: bool = False) -> None:
    """
    Download daily OHLCV for every ticker from START_DATE and cache one CSV
    per ticker. Skips tickers whose CSV already exists unless force=True, so
    the notebook stays reproducible offline once the cache is built.

    Prices are dividend/split adjusted (auto_adjust=True), which keeps daily
    returns economically meaningful.
    """
    import yfinance as yf

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        out = raw_dir / f"{ticker}.csv"
        if out.exists() and not force:
            print(f"  {ticker:6s} cached ({out.name})")
            continue
        df = yf.download(ticker, start=START_DATE, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.to_csv(out)
        print(f"  {ticker:6s} downloaded: {len(df):,} rows "
              f"({df.index.min().date()} to {df.index.max().date()})")


def load_panel(raw_dir: str | Path) -> pd.DataFrame:
    """
    Load the cached CSVs into one long panel sorted by (ticker, date).

    Columns: date, ticker, open, high, low, close, volume, plus
    daily simple and log returns computed within each ticker.
    """
    raw_dir = Path(raw_dir)
    frames = []
    for ticker in TICKERS:
        df = pd.read_csv(raw_dir / f"{ticker}.csv", parse_dates=["Date"])
        df.columns = [c.lower() for c in df.columns]
        df["ticker"] = ticker
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])

    grp = panel.groupby("ticker")["close"]
    panel["return"] = grp.pct_change()
    panel["log_return"] = np.log(panel["close"]).groupby(panel["ticker"]).diff()
    return panel.reset_index(drop=True)


# ── Auditing ──────────────────────────────────────────────────────────────────

def audit_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Print a data-quality report and return a per-ticker summary: row counts,
    date coverage, missing values, zero/negative prices, and duplicate
    (ticker, date) keys. Time-series audits care about calendar gaps too, so
    the maximum gap between consecutive trading days is included.
    """
    n_dupes = panel.duplicated(subset=["ticker", "date"]).sum()
    print(f"Panel shape      : {panel.shape[0]:,} rows x {panel.shape[1]} columns")
    print(f"Duplicate keys   : {n_dupes:,} (ticker, date) pairs")
    print(f"Missing values   : {panel[['open', 'high', 'low', 'close', 'volume']].isna().sum().sum():,}")
    print(f"Non-positive close: {(panel['close'] <= 0).sum():,}")

    rows = []
    for ticker, g in panel.groupby("ticker"):
        gaps = g["date"].diff().dt.days
        rows.append({
            "ticker": ticker,
            "rows": len(g),
            "first": g["date"].min().date(),
            "last": g["date"].max().date(),
            "missing": int(g[["open", "high", "low", "close", "volume"]].isna().sum().sum()),
            "max_gap_days": int(gaps.max()) if gaps.notna().any() else 0,
            "mean_daily_return_%": round(g["return"].mean() * 100, 4),
            "daily_vol_%": round(g["return"].std() * 100, 3),
        })
    return pd.DataFrame(rows).set_index("ticker")


def extreme_days(panel: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the n most extreme single-day moves across the whole panel."""
    cols = ["date", "ticker", "close", "return"]
    worst = panel.nsmallest(n, "return")[cols].assign(direction="drop")
    best = panel.nlargest(n, "return")[cols].assign(direction="gain")
    out = pd.concat([best, worst]).sort_values("return", ascending=False)
    out["return_%"] = (out["return"] * 100).round(2)
    return out.drop(columns="return").reset_index(drop=True)


# ── Splitting ─────────────────────────────────────────────────────────────────

def split_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronological split: train strictly before SPLIT_DATE, test from
    SPLIT_DATE on. Shuffling is never used; with time series a random split
    would leak future information into training.
    """
    split = pd.Timestamp(SPLIT_DATE)
    train = panel[panel["date"] < split].reset_index(drop=True)
    test = panel[panel["date"] >= split].reset_index(drop=True)
    print(f"Train: {len(train):,} rows  ({train['date'].min().date()} to {train['date'].max().date()})")
    print(f"Test : {len(test):,} rows  ({test['date'].min().date()} to {test['date'].max().date()})")
    print(f"Test share: {len(test) / len(panel) * 100:.1f}% of rows")
    return train, test
