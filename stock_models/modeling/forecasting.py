"""
forecasting.py
--------------
Task 1: next-day price forecasting.

One generic model (a pooled LightGBM trained on every stock's history) plus
classical per-series baselines. All models are evaluated per stock on the
chronological test period, at the price level, against the same rows.
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from stock_models.config import (
    ARIMA_GRID,
    LGBM_FORECAST_PARAMS,
    SPLIT_DATE,
    TICKERS,
)
from stock_models.features import FORECAST_FEATURES


# ── Metrics ──────────────────────────────────────────────────────────────────

def price_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """RMSE, MAE, MAPE, and forecast bias on the price level."""
    err = y_pred - y_true
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "mape_%": float(np.mean(np.abs(err) / y_true) * 100),
        "bias": float(np.mean(err)),
    }


def per_stock_metrics(test: pd.DataFrame, predictions: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Evaluate every model on every stock over identical test rows.

    `predictions` maps model name -> price predictions aligned to test.index.
    Returns a tidy frame indexed by (model, ticker).
    """
    rows = []
    for model_name, preds in predictions.items():
        for ticker in TICKERS:
            mask = test["ticker"] == ticker
            m = price_metrics(test.loc[mask, "target_price"], preds[mask])
            rows.append({"model": model_name, "ticker": ticker, **m})
    out = pd.DataFrame(rows).set_index(["model", "ticker"])
    return out.round(3)


# ── Classical baselines ──────────────────────────────────────────────────────

def baseline_predictions(panel: pd.DataFrame, test: pd.DataFrame) -> dict[str, pd.Series]:
    """
    Naive (random walk), 5-day moving average, and simple exponential
    smoothing predictions for the next-day close, aligned to the test rows.

    Naive predicts tomorrow's close as today's close; for daily equity prices
    this random-walk forecast is the benchmark every other model must beat.
    SES uses an alpha fitted on the training slice only, then runs the
    recursion over the full history so test forecasts are one-step-ahead.
    """
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    preds = {"Naive (random walk)": test["close"].copy()}

    ma5_map, ses_map = {}, {}
    split = pd.Timestamp(SPLIT_DATE)
    for ticker, g in panel.groupby("ticker"):
        g = g.sort_values("date")
        closes = g["close"].reset_index(drop=True)
        dates = g["date"].reset_index(drop=True)

        ma5 = closes.rolling(5).mean()
        ma5_map.update(dict(zip(zip([ticker] * len(g), dates), ma5)))

        train_closes = closes[dates < split]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alpha = (
                SimpleExpSmoothing(train_closes.to_numpy())
                .fit(optimized=True)
                .params["smoothing_level"]
            )
            level = (
                SimpleExpSmoothing(closes.to_numpy())
                .fit(smoothing_level=alpha, optimized=False)
                .fittedvalues
            )
        # fittedvalues[t] is the one-step-ahead forecast OF y_t; the forecast
        # made AT t for t+1 is the smoothed level after observing y_t.
        ses_level = alpha * closes + (1 - alpha) * pd.Series(level)
        ses_map.update(dict(zip(zip([ticker] * len(g), dates), ses_level)))

    keys = list(zip(test["ticker"], test["date"]))
    preds["Moving average (5d)"] = pd.Series([ma5_map[k] for k in keys], index=test.index)
    preds["Exp. smoothing (SES)"] = pd.Series([ses_map[k] for k in keys], index=test.index)
    return preds


# ── ARIMA ────────────────────────────────────────────────────────────────────

def select_arima_order(panel: pd.DataFrame, ticker: str) -> tuple[tuple, pd.DataFrame]:
    """
    Pick one ARIMA order by AIC on the reference stock's training log-prices.
    The chosen order is then applied unchanged to every stock, which keeps the
    forecasting model specification identical across the universe.
    """
    from statsmodels.tsa.arima.model import ARIMA

    g = panel[panel["ticker"] == ticker].sort_values("date")
    train_log = np.log(g.loc[g["date"] < pd.Timestamp(SPLIT_DATE), "close"]).to_numpy()

    rows = []
    for order in ARIMA_GRID:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ARIMA(train_log, order=order).fit()
            rows.append({"order": order, "aic": res.aic})
        except Exception:
            continue
    table = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    return tuple(table.loc[0, "order"]), table


def arima_predictions(
    panel: pd.DataFrame, test: pd.DataFrame, order: tuple
) -> pd.Series:
    """
    One-step-ahead ARIMA price forecasts over the test period for every stock.

    Per stock: fit on training log-prices, then apply the fitted parameters to
    the full history (no refitting) so each test-day forecast uses information
    up to the previous close only.
    """
    from statsmodels.tsa.arima.model import ARIMA

    split = pd.Timestamp(SPLIT_DATE)
    pred_map = {}
    for ticker, g in panel.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        log_close = np.log(g["close"]).to_numpy()
        n_train = int((g["date"] < split).sum())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ARIMA(log_close[:n_train], order=order).fit()
            res_full = res.apply(log_close)
            one_step = res_full.get_prediction().predicted_mean
        # one_step[t] forecasts log price at t given data through t-1; the
        # forecast made AT date t for t+1 therefore lives at position t+1.
        forecast_for_next = np.exp(np.append(one_step[1:], np.nan))
        pred_map.update(dict(zip(zip([ticker] * len(g), g["date"]), forecast_for_next)))

    keys = list(zip(test["ticker"], test["date"]))
    return pd.Series([pred_map[k] for k in keys], index=test.index)


def arima_prediction_intervals(
    panel: pd.DataFrame, ticker: str, order: tuple, last_n: int = 120
) -> pd.DataFrame:
    """
    95% one-step-ahead prediction intervals for one stock's last_n test days,
    from the same fixed-order ARIMA. Returned on the price scale.
    """
    from statsmodels.tsa.arima.model import ARIMA

    split = pd.Timestamp(SPLIT_DATE)
    g = panel[panel["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    log_close = np.log(g["close"]).to_numpy()
    n_train = int((g["date"] < split).sum())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(log_close[:n_train], order=order).fit()
        res_full = res.apply(log_close)
        pr = res_full.get_prediction()
        ci = pr.conf_int(alpha=0.05)

    out = pd.DataFrame({
        "date": g["date"],
        "actual": g["close"],
        "forecast": np.exp(pr.predicted_mean),
        "lower": np.exp(ci[:, 0]),
        "upper": np.exp(ci[:, 1]),
    })
    return out.tail(last_n).reset_index(drop=True)


# ── Generic pooled model ─────────────────────────────────────────────────────

def fit_pooled_lgbm(train: pd.DataFrame) -> lgb.LGBMRegressor:
    """
    The generic model required by the brief: ONE LightGBM regressor trained on
    every stock's feature rows at once (ticker is just another categorical
    feature). It predicts the next-day log return, which is converted back to
    a price for evaluation.
    """
    model = lgb.LGBMRegressor(**LGBM_FORECAST_PARAMS)
    model.fit(train[FORECAST_FEATURES], train["target_return"], categorical_feature=["ticker"])
    return model


def lgbm_price_predictions(model: lgb.LGBMRegressor, frame: pd.DataFrame) -> pd.Series:
    """Convert predicted next-day log returns into next-day price forecasts."""
    r_hat = model.predict(frame[FORECAST_FEATURES])
    return frame["close"] * np.exp(r_hat)


def walk_forward_lgbm(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """
    Expanding-window walk-forward: refit the pooled model at the start of each
    test year on all data available before that year, then predict that year.
    This mimics production retraining as new data arrives.
    """
    full = pd.concat([train, test], ignore_index=True)
    preds = pd.Series(np.nan, index=test.index)
    for year in sorted(test["date"].dt.year.unique()):
        cutoff = pd.Timestamp(f"{year}-01-01")
        fit_rows = full[full["date"] < cutoff]
        model = lgb.LGBMRegressor(**LGBM_FORECAST_PARAMS)
        model.fit(
            fit_rows[FORECAST_FEATURES], fit_rows["target_return"],
            categorical_feature=["ticker"],
        )
        mask = test["date"].dt.year == year
        preds[mask.to_numpy()] = lgbm_price_predictions(model, test[mask]).to_numpy()
    return preds
