"""
features.py
-----------
Feature engineering for the three tasks.

Everything here is computed from past information only (lags, rolling windows
shifted to exclude the current day where needed), so the features are safe to
use for next-day prediction without lookahead leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_models.config import (
    EPISODE_SPACING,
    EVENT_THRESHOLD,
    HIGH_LOOKBACK,
    MOMENTUM_WINDOW,
    RELEVANCE_GRADES,
    RETURN_LAGS,
    ROLLING_WINDOWS,
    SPLIT_DATE,
    TICKERS,
    VOL_WINDOW,
)

# ret_lag_0 is the current day's own return (known at the close, when the
# prediction for tomorrow is made); ret_lag_k is the return k days earlier.
FORECAST_FEATURES = (
    [f"ret_lag_{k - 1}" for k in RETURN_LAGS]
    + [f"ret_mean_{w}" for w in ROLLING_WINDOWS]
    + [f"ret_std_{w}" for w in ROLLING_WINDOWS]
    + ["volume_change", "dist_52w_high", "day_of_week", "ticker"]
)

SURVIVAL_COVARIATES = ["vol_21", "mom_21", "dist_52w_high", "rsi_14", "volume_trend"]


# ── Forecasting / ranking features ───────────────────────────────────────────

def add_model_features(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Add lagged-return, rolling, volume, and calendar features per ticker, plus
    the next-day targets used by the forecasting and ranking tasks.

    Every feature at date t uses information up to and including t, and the
    targets (target_return, target_price) refer to t+1, so a model trained on
    these rows predicts strictly forward.
    """
    df = panel.copy().sort_values(["ticker", "date"])
    g = df.groupby("ticker", group_keys=False)

    for k in RETURN_LAGS:
        df[f"ret_lag_{k - 1}"] = g["log_return"].shift(k - 1)
    for w in ROLLING_WINDOWS:
        df[f"ret_mean_{w}"] = g["log_return"].transform(lambda s: s.rolling(w).mean())
        df[f"ret_std_{w}"] = g["log_return"].transform(lambda s: s.rolling(w).std())

    df["volume_change"] = g["volume"].pct_change()
    roll_max = g["close"].transform(lambda s: s.rolling(HIGH_LOOKBACK, min_periods=60).max())
    df["dist_52w_high"] = df["close"] / roll_max - 1
    df["day_of_week"] = df["date"].dt.dayofweek
    df["ticker"] = df["ticker"].astype("category")

    df["target_return"] = g["log_return"].shift(-1)
    df["target_price"] = g["close"].shift(-1)
    df["target_date"] = g["date"].shift(-1)
    return df


def make_forecast_frames(
    featured: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Drop warm-up rows with incomplete features and rows without a next-day
    target, then split chronologically. Returns (train, test) frames that
    contain FORECAST_FEATURES plus targets and identifiers.

    The training filter uses the TARGET's date, not the feature date: a row on
    the last trading day before the split has its label on the first test day,
    and including it would leak one test-period label into training.
    """
    cols = FORECAST_FEATURES + ["date", "close", "target_return", "target_price",
                                "target_date"]
    df = featured.dropna(subset=[c for c in cols if c != "ticker"])[cols].copy()
    split = pd.Timestamp(SPLIT_DATE)
    train = df[df["target_date"] < split].reset_index(drop=True)
    test = df[df["date"] >= split].reset_index(drop=True)
    return train, test


# ── Survival episodes ────────────────────────────────────────────────────────

def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Classic RSI on closes; bounded 0-100, momentum-style covariate."""
    delta = close.diff()
    up = delta.clip(lower=0).rolling(window).mean()
    down = (-delta.clip(upper=0)).rolling(window).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_survival_episodes(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Build time-to-event episodes: the event is a daily simple return of at
    least EVENT_THRESHOLD (a 5%+ up-day). A new episode starts every
    EPISODE_SPACING trading days per ticker; its duration is the number of
    trading days until the next event, right-censored at the end of the data.

    Censoring against leakage: episodes that start before SPLIT_DATE belong to
    the training set, and if their event happens after the split, the episode
    is censored at the split boundary so no post-split information reaches
    training. Test episodes start on or after SPLIT_DATE.

    Episodes overlap by construction (a new one starts every 5 days while the
    previous may still be running). That correlation is the price of having
    enough observations per ticker, and is flagged as a limitation.
    """
    split = pd.Timestamp(SPLIT_DATE)
    rows = []
    for ticker, g in panel.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        ret = g["return"].to_numpy()
        dates = g["date"].to_numpy()
        n = len(g)

        # covariates, all computed from information up to the episode start
        vol = g["log_return"].rolling(VOL_WINDOW).std()
        mom = g["close"].pct_change(MOMENTUM_WINDOW)
        roll_max = g["close"].rolling(HIGH_LOOKBACK, min_periods=60).max()
        dist_high = g["close"] / roll_max - 1
        rsi = _rsi(g["close"])
        vtrend = g["volume"].rolling(5).mean() / g["volume"].rolling(VOL_WINDOW).mean()

        event_idx = np.flatnonzero(ret >= EVENT_THRESHOLD)
        split_pos = int(np.searchsorted(dates, np.datetime64(split)))

        for start in range(VOL_WINDOW + 1, n - 1, EPISODE_SPACING):
            nxt = event_idx[event_idx > start]
            if len(nxt):
                duration, event = int(nxt[0] - start), 1
            else:
                duration, event = int(n - 1 - start), 0
            if duration == 0:
                continue

            is_train = start < split_pos
            if is_train and start + duration >= split_pos:
                # censor training episodes at the split boundary
                duration, event = int(split_pos - 1 - start), 0
                if duration <= 0:
                    continue

            rows.append({
                "ticker": ticker,
                "start_date": g.loc[start, "date"],
                "start_idx": start,
                "duration": duration,
                "event": event,
                "vol_21": vol.iloc[start],
                "mom_21": mom.iloc[start],
                "dist_52w_high": dist_high.iloc[start],
                "rsi_14": rsi.iloc[start],
                "volume_trend": vtrend.iloc[start],
                "set": "train" if is_train else "test",
            })

    episodes = pd.DataFrame(rows).dropna(subset=SURVIVAL_COVARIATES)
    return episodes.reset_index(drop=True)


def episodes_to_sksurv(episodes: pd.DataFrame):
    """
    Convert an episode frame to (X, y) in scikit-survival format: X is the
    numeric covariate matrix with one-hot ticker columns, y is a structured
    array of (event, duration).
    """
    from sksurv.util import Surv

    frame = episodes[SURVIVAL_COVARIATES + ["ticker"]].copy()
    # Fixed category list so train and test produce identical dummy columns
    # even if a ticker were missing from one of the sets.
    frame["ticker"] = pd.Categorical(frame["ticker"], categories=TICKERS)
    X = pd.get_dummies(frame, columns=["ticker"], drop_first=True).astype(float)
    y = Surv.from_arrays(
        event=episodes["event"].astype(bool), time=episodes["duration"].astype(float)
    )
    return X, y


# ── Ranking relevance ────────────────────────────────────────────────────────

def add_ranking_relevance(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Within each trading day, rank stocks by realized next-day return and map
    ranks to graded relevance (best stock gets the highest grade). Days are
    the ranking queries; grades feed NDCG and the LambdaRank objective.
    """
    df = frame.copy()
    df["day_rank"] = df.groupby("date")["target_return"].rank(
        ascending=False, method="first"
    )
    df["relevance"] = df["day_rank"].map(RELEVANCE_GRADES).fillna(0).astype(int)
    return df
