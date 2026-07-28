"""
Task 1: next-day price forecasting.

One generic model (a pooled LightGBM trained on every stock's history) plus
classical per-series baselines. All models are evaluated per stock on the
chronological test period, at both the price and the return scale, against the
same rows.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

from stock_models.config import (
    ALPHA,
    ARIMA_GRID,
    LGBM_FORECAST_PARAMS,
    LJUNG_BOX_LAGS,
    SPLIT_DATE,
    TICKERS,
)
from stock_models.features import FORECAST_FEATURES


@contextmanager
def _fit_warnings(collector: list[str], label: str):
    """
    Silence only the date-frequency warning statsmodels raises on every fit of
    an irregular trading-day series, and record convergence failures instead of
    discarding them. A blanket filter would let a model that never converged
    pass unnoticed inside these per-stock loops, which is exactly the failure
    the reported forecasts would then inherit.
    """
    from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=ValueWarning)
        yield
    for w in caught:
        if issubclass(w.category, ConvergenceWarning):
            collector.append(f"{label}: {w.category.__name__}")


def _report_convergence(issues: list[str], label: str) -> None:
    """Print what a blanket warning filter would have hidden."""
    if issues:
        print(f"{label}: {len(issues)} convergence warning(s) -> {sorted(set(issues))}")
    else:
        print(f"{label}: all fits converged.")


def forecast_metrics(y_true: pd.Series, y_pred: pd.Series, close_today: pd.Series) -> dict:
    """
    Price-scale and return-scale accuracy for one stock.

    The price-scale figures are what a desk quotes, but they are dominated by
    the stock's own volatility, so a 1.5% MAPE on TSLA and on V describe very
    different forecasts and neither number says whether the model has skill.
    Converting both series to the implied next-day return (forecast divided by
    today's close, minus one) puts every stock on one scale and asks the only
    question that matters: does the forecast explain any of tomorrow's move?
    An R2 near zero means the model reproduced "tomorrow equals today"; a
    negative value means it did worse than predicting the mean return.
    """
    r_true = y_true / close_today - 1
    r_pred = y_pred / close_today - 1
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape_%": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "bias": float(np.mean(y_pred - y_true)),
        "rmse_return_bps": float(np.sqrt(mean_squared_error(r_true, r_pred)) * 1e4),
        "r2_return": float(r2_score(r_true, r_pred)),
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
            m = forecast_metrics(
                test.loc[mask, "target_price"], preds[mask], test.loc[mask, "close"]
            )
            rows.append({"model": model_name, "ticker": ticker, **m})
    out = pd.DataFrame(rows).set_index(["model", "ticker"])
    return out.round({
        "rmse": 3, "mae": 3, "mape_%": 3, "bias": 3,
        "rmse_return_bps": 1, "r2_return": 5,
    })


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
    issues: list[str] = []
    split = pd.Timestamp(SPLIT_DATE)
    for ticker, g in panel.groupby("ticker"):
        g = g.sort_values("date")
        closes = g["close"].reset_index(drop=True)
        dates = g["date"].reset_index(drop=True)

        ma5 = closes.rolling(5).mean()
        ma5_map.update(dict(zip(zip([ticker] * len(g), dates), ma5)))

        train_closes = closes[dates < split]
        with _fit_warnings(issues, ticker):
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

    _report_convergence(issues, "Simple exponential smoothing")
    keys = list(zip(test["ticker"], test["date"]))
    preds["Moving average (5d)"] = pd.Series([ma5_map[k] for k in keys], index=test.index)
    preds["Exp. smoothing (SES)"] = pd.Series([ses_map[k] for k in keys], index=test.index)
    return preds


def select_arima_order(panel: pd.DataFrame, ticker: str) -> tuple[tuple, pd.DataFrame]:
    """
    Pick one ARIMA order by AIC on the reference stock's training log-prices.
    The chosen order is then applied unchanged to every stock, which keeps the
    forecasting model specification identical across the universe.
    """
    from statsmodels.tsa.arima.model import ARIMA

    g = panel[panel["ticker"] == ticker].sort_values("date")
    train_log = np.log(g.loc[g["date"] < pd.Timestamp(SPLIT_DATE), "close"]).to_numpy()

    rows, issues = [], []
    for order in ARIMA_GRID:
        try:
            with _fit_warnings(issues, f"order {order}"):
                res = ARIMA(train_log, order=order).fit()
            rows.append({"order": order, "aic": res.aic})
        except Exception:
            continue
    _report_convergence(issues, f"ARIMA order search on {ticker}")
    table = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    return tuple(table.loc[0, "order"]), table


def arima_residual_diagnostics(
    panel: pd.DataFrame, ticker: str, order: tuple, lags: tuple = LJUNG_BOX_LAGS
) -> pd.DataFrame:
    """
    Ljung-Box test on the fitted ARIMA residuals, the closing step of the
    Box-Jenkins loop. AIC only ranks candidate orders against each other; it
    cannot say whether the winner actually left white noise behind, and an
    order whose residuals are still autocorrelated has structure the model
    failed to capture. H0 is "no autocorrelation up to lag k", so p above the
    significance level is the outcome that validates the specification.

    The test is run twice, on the residuals and on their squares. Splitting it
    that way is what makes a rejection interpretable: leftover autocorrelation
    in the residuals means the model missed structure in the *mean*, which a
    richer ARIMA order could capture, while autocorrelation only in the squares
    means the leftover structure is in the *variance* (volatility clustering),
    which no ARIMA order can fix because ARIMA models the mean. A plain
    Ljung-Box also over-rejects when volatility clusters, so reading the two
    columns together avoids blaming the order for a variance problem.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.arima.model import ARIMA

    p, d, q = order
    g = panel[panel["ticker"] == ticker].sort_values("date")
    train_log = np.log(g.loc[g["date"] < pd.Timestamp(SPLIT_DATE), "close"]).to_numpy()

    issues: list[str] = []
    with _fit_warnings(issues, ticker):
        res = ARIMA(train_log, order=order).fit()
    _report_convergence(issues, f"ARIMA{order} residual fit on {ticker}")

    # The first d + p residuals cover the differencing and state initialization,
    # so they are not comparable with the rest of the series.
    resid = res.resid[d + p:]

    # Degrees of freedom drop by the p + q estimated parameters for the mean
    # test; the squared-residual test estimates none of them, so it takes none.
    mean_test = acorr_ljungbox(resid, lags=list(lags), model_df=p + q)
    var_test = acorr_ljungbox(resid**2, lags=list(lags))

    out = pd.DataFrame({
        "lb_stat": mean_test["lb_stat"],
        "p_value": mean_test["lb_pvalue"],
        "residuals_white_noise": mean_test["lb_pvalue"] > ALPHA,
        "lb_stat_squared": var_test["lb_stat"],
        "p_value_squared": var_test["lb_pvalue"],
        "no_volatility_clustering": var_test["lb_pvalue"] > ALPHA,
    })
    out.index.name = "lag"
    return out.round(4)


def arima_predictions(panel: pd.DataFrame, test: pd.DataFrame, order: tuple) -> pd.Series:
    """
    One-step-ahead ARIMA price forecasts over the test period for every stock.

    Per stock: fit on training log-prices, then apply the fitted parameters to
    the full history (no refitting) so each test-day forecast uses information
    up to the previous close only.
    """
    from statsmodels.tsa.arima.model import ARIMA

    split = pd.Timestamp(SPLIT_DATE)
    pred_map, issues = {}, []
    for ticker, g in panel.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        log_close = np.log(g["close"]).to_numpy()
        n_train = int((g["date"] < split).sum())
        with _fit_warnings(issues, ticker):
            res = ARIMA(log_close[:n_train], order=order).fit()
            res_full = res.apply(log_close)
            one_step = res_full.get_prediction().predicted_mean
        # one_step[t] forecasts log price at t given data through t-1; the
        # forecast made AT date t for t+1 therefore lives at position t+1.
        forecast_for_next = np.exp(np.append(one_step[1:], np.nan))
        pred_map.update(dict(zip(zip([ticker] * len(g), g["date"]), forecast_for_next)))

    _report_convergence(issues, f"ARIMA{order} per-stock fits")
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

    issues: list[str] = []
    with _fit_warnings(issues, ticker):
        res = ARIMA(log_close[:n_train], order=order).fit()
        res_full = res.apply(log_close)
        pr = res_full.get_prediction()
        ci = pr.conf_int(alpha=ALPHA)
    _report_convergence(issues, f"ARIMA{order} intervals on {ticker}")

    out = pd.DataFrame({
        "date": g["date"],
        "actual": g["close"],
        "forecast": np.exp(pr.predicted_mean),
        "lower": np.exp(ci[:, 0]),
        "upper": np.exp(ci[:, 1]),
    })
    return out.tail(last_n).reset_index(drop=True)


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
