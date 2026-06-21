"""
survival.py
-----------
Task 2: time until the next 5%+ up-day, framed as survival analysis.

One pooled model is fitted on episodes from every stock (ticker enters as a
covariate); performance is then reported per stock with the concordance index,
plus an integrated Brier score on the pooled test set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_models.config import GBSA_PARAMS, RSF_PARAMS, TICKERS
from stock_models.features import episodes_to_sksurv

# ── Non-parametric exploration ───────────────────────────────────────────────

def km_curves(episodes: pd.DataFrame) -> dict:
    """Fit one Kaplan-Meier curve per ticker on training episodes."""
    from lifelines import KaplanMeierFitter

    curves = {}
    for ticker in TICKERS:
        g = episodes[episodes["ticker"] == ticker]
        kmf = KaplanMeierFitter(label=ticker)
        kmf.fit(g["duration"], g["event"])
        curves[ticker] = kmf
    return curves


def independent_episodes(episodes: pd.DataFrame) -> pd.DataFrame:
    """
    Greedily select non-overlapping episodes per ticker: each kept episode
    starts only after the previous kept one has ended (event or censoring).

    The full episode set overlaps by construction (a new start every 5 trading
    days), which is fine for fitting and ranking models but pseudo-replicates
    events for any test that assumes independent subjects. The log-rank test is
    therefore run on this independent subset only.
    """
    kept = []
    for _, g in episodes.groupby("ticker"):
        g = g.sort_values("start_idx")
        last_end = -1
        for _, row in g.iterrows():
            if row["start_idx"] > last_end:
                kept.append(row)
                last_end = row["start_idx"] + row["duration"]
    return pd.DataFrame(kept).reset_index(drop=True)


def logrank_pair(episodes: pd.DataFrame, ticker_a: str, ticker_b: str):
    """
    Log-rank test on INDEPENDENT (non-overlapping) episodes: do two stocks
    share the same time-to-gain distribution? Returns (result, n_a, n_b).
    """
    from lifelines.statistics import logrank_test

    ind = independent_episodes(episodes)
    a = ind[ind["ticker"] == ticker_a]
    b = ind[ind["ticker"] == ticker_b]
    result = logrank_test(
        a["duration"], b["duration"],
        event_observed_A=a["event"], event_observed_B=b["event"],
    )
    return result, len(a), len(b)


def censoring_summary(episodes: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker episode counts, event counts, and censoring share."""
    out = (
        episodes.groupby(["ticker", "set"])
        .agg(episodes=("event", "size"), events=("event", "sum"),
             median_duration=("duration", "median"))
        .reset_index()
    )
    out["censored_%"] = ((1 - out["events"] / out["episodes"]) * 100).round(1)
    return out


# ── Models ───────────────────────────────────────────────────────────────────

def fit_survival_models(train_episodes: pd.DataFrame) -> dict:
    """
    Fit the three pooled covariate models: Cox proportional hazards,
    Random Survival Forest, and Gradient Boosted Survival Analysis.
    """
    from sksurv.ensemble import (
        GradientBoostingSurvivalAnalysis,
        RandomSurvivalForest,
    )
    from sksurv.linear_model import CoxPHSurvivalAnalysis

    X_train, y_train = episodes_to_sksurv(train_episodes)
    models = {
        "Cox PH": CoxPHSurvivalAnalysis(alpha=0.01),
        "Random Survival Forest": RandomSurvivalForest(**RSF_PARAMS),
        "Gradient Boosted SA": GradientBoostingSurvivalAnalysis(**GBSA_PARAMS),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


# ── Evaluation ───────────────────────────────────────────────────────────────

def cindex_per_ticker(models: dict, test_episodes: pd.DataFrame) -> pd.DataFrame:
    """
    Concordance index per stock per model on test episodes. Higher risk score
    should mean a sooner 5%+ up-day; 0.5 is random, 1.0 is perfect ordering.
    Stocks where the event is rare carry few test events, so their C-index is
    noisy; event counts are reported alongside.
    """
    from sksurv.metrics import concordance_index_censored

    X_test, _ = episodes_to_sksurv(test_episodes)
    rows = []
    for ticker in TICKERS:
        mask = (test_episodes["ticker"] == ticker).to_numpy()
        sub = test_episodes[mask]
        if sub["event"].sum() < 3:
            continue
        for name, model in models.items():
            risk = model.predict(X_test[mask])
            ci, *_ = concordance_index_censored(
                sub["event"].astype(bool).to_numpy(),
                sub["duration"].to_numpy(),
                risk,
            )
            rows.append({
                "ticker": ticker, "model": name,
                "c_index": round(ci, 4),
                "episodes": len(sub), "events": int(sub["event"].sum()),
            })
    return pd.DataFrame(rows)


def cindex_table(cindex_long: pd.DataFrame) -> pd.DataFrame:
    """
    Wide per-stock C-index (ticker rows, model columns) with the test event
    count, the numeric companion to the heatmap so the per-stock values are
    cross-checkable rather than only readable off a color scale. Sorted by
    event count so the well-populated, more reliable stocks read first.
    """
    wide = cindex_long.pivot(index="ticker", columns="model", values="c_index")
    wide.columns.name = None
    wide["test_events"] = cindex_long.groupby("ticker")["events"].first()
    return wide.sort_values("test_events", ascending=False)


def pooled_cindex(models: dict, test_episodes: pd.DataFrame) -> pd.DataFrame:
    """Overall (all stocks pooled) concordance index per model."""
    from sksurv.metrics import concordance_index_censored

    X_test, _ = episodes_to_sksurv(test_episodes)
    rows = []
    for name, model in models.items():
        risk = model.predict(X_test)
        ci, *_ = concordance_index_censored(
            test_episodes["event"].astype(bool).to_numpy(),
            test_episodes["duration"].to_numpy(),
            risk,
        )
        rows.append({"model": name, "c_index": round(ci, 4)})
    return pd.DataFrame(rows).set_index("model")


def integrated_brier(models: dict, train_episodes: pd.DataFrame,
                     test_episodes: pd.DataFrame) -> pd.DataFrame:
    """
    Integrated Brier score on the pooled test set (lower is better). The time
    grid is restricted to where both train and test have follow-up, as the
    estimator requires.
    """
    from sksurv.metrics import integrated_brier_score

    X_test, y_test = episodes_to_sksurv(test_episodes)
    _, y_train = episodes_to_sksurv(train_episodes)

    t_max = min(train_episodes["duration"].max(), test_episodes["duration"].max())
    times = np.percentile(
        test_episodes.loc[test_episodes["event"] == 1, "duration"], np.linspace(10, 80, 15)
    )
    times = np.unique(np.clip(times, 1, t_max - 1))

    rows = []
    for name, model in models.items():
        surv_fns = model.predict_survival_function(X_test)
        preds = np.asarray([[fn(t) for t in times] for fn in surv_fns])
        ibs = integrated_brier_score(y_train, y_test, preds, times)
        rows.append({"model": name, "integrated_brier": round(ibs, 4)})
    return pd.DataFrame(rows).set_index("model")
