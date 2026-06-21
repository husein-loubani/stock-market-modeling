"""
ranking.py
----------
Task 3: rank the ten stocks each day by expected next-day gain.

Each trading day is a ranking query and the stocks are its items, with graded
relevance derived from the realized next-day return. Two approaches from the
learning-to-rank family are compared: pointwise (a regressor whose scores are
sorted) and pairwise (LightGBM's LambdaRank objective).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

from stock_models.config import LGBM_FORECAST_PARAMS, LGBM_RANKER_PARAMS, NDCG_K
from stock_models.features import FORECAST_FEATURES


def _by_day(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort rows so each day's stocks are contiguous (required for groups)."""
    return frame.sort_values(["date", "ticker"]).reset_index(drop=True)


# ── Models ───────────────────────────────────────────────────────────────────

def fit_pointwise(train: pd.DataFrame) -> lgb.LGBMRegressor:
    """
    Pointwise ranking: regress the next-day return for each stock
    independently, then sort by the predicted score at inference.
    """
    train = _by_day(train)
    model = lgb.LGBMRegressor(**LGBM_FORECAST_PARAMS)
    model.fit(train[FORECAST_FEATURES], train["target_return"],
              categorical_feature=["ticker"])
    return model


def fit_lambdarank(train: pd.DataFrame) -> lgb.LGBMRanker:
    """
    Pairwise ranking: LambdaRank learns from within-day comparisons between
    stocks and optimizes NDCG directly, using graded relevance labels.
    """
    train = _by_day(train)
    groups = train.groupby("date", sort=True).size().to_list()
    model = lgb.LGBMRanker(**LGBM_RANKER_PARAMS)
    model.fit(train[FORECAST_FEATURES], train["relevance"], group=groups,
              categorical_feature=["ticker"])
    return model


def score_frame(model, test: pd.DataFrame, name: str) -> pd.DataFrame:
    """Attach a model's scores to the (day-sorted) test frame."""
    test = _by_day(test)
    test[name] = model.predict(test[FORECAST_FEATURES])
    return test


# ── Metrics ──────────────────────────────────────────────────────────────────

def ranking_metrics(test: pd.DataFrame, score_col: str, k: int = NDCG_K) -> dict:
    """
    Mean NDCG@k, Precision@k, and MRR across test days.

    Relevant for Precision/MRR means the stock finished in the day's actual
    top k by realized return. A random-ordering baseline for Precision@k on a
    10-stock universe is k/10, which anchors how much signal the model adds.
    """
    ndcgs, precisions, rrs = [], [], []
    for _, day in test.groupby("date"):
        if len(day) < k + 1:
            continue
        rel = day["relevance"].to_numpy()
        scores = day[score_col].to_numpy()
        ndcgs.append(ndcg_score([rel], [scores], k=k))

        order = np.argsort(scores)[::-1]
        actual_topk = set(np.argsort(day["target_return"].to_numpy())[::-1][:k])
        predicted_topk = order[:k]
        precisions.append(len(set(predicted_topk) & actual_topk) / k)

        rr = 0.0
        for rank, idx in enumerate(order, start=1):
            if idx in actual_topk:
                rr = 1.0 / rank
                break
        rrs.append(rr)

    return {
        f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
        f"Precision@{k}": round(float(np.mean(precisions)), 4),
        "MRR": round(float(np.mean(rrs)), 4),
        "days": len(ndcgs),
    }


def random_baseline_metrics(test: pd.DataFrame, k: int = NDCG_K, seed: int = 0) -> dict:
    """The same metrics for a random ordering: the no-skill reference point."""
    rng = np.random.default_rng(seed)
    shuffled = test.copy()
    shuffled["random_score"] = rng.normal(size=len(shuffled))
    out = ranking_metrics(shuffled, "random_score", k)
    return out


# ── Business backtest ────────────────────────────────────────────────────────

def backtest(test: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """
    Translate ranks into money: each day, hold the model's top pick (or an
    equal-weight basket of its top 3) for the next day, against holding all
    ten stocks equally. Returns a daily frame with realized simple returns.
    """
    days = []
    for date, day in test.groupby("date"):
        simple = np.exp(day["target_return"].to_numpy()) - 1
        order = np.argsort(day[score_col].to_numpy())[::-1]
        days.append({
            "date": date,
            "top1": simple[order[0]],
            "top3": simple[order[:3]].mean(),
            "equal_weight": simple.mean(),
        })
    daily = pd.DataFrame(days).set_index("date").sort_index()
    return daily


def backtest_summary(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Risk and return per strategy. The annualized return is geometric (compounded
    from realized growth), which accounts for volatility drag; an arithmetic-mean
    annualization would flatter the more volatile strategies. The Sharpe ratio is
    annualized and assumes a zero risk-free rate (a simplification, reasonable on
    a daily gross series), and the max drawdown is the largest peak-to-trough fall
    of the cumulative growth curve. The two together turn the headline return into
    a risk-adjusted picture: a strategy that compounds fast but only by riding a
    far more volatile, deeper-drawdown path is not strictly better.
    """
    rows = []
    for col in daily.columns:
        r = daily[col]
        growth = float((1 + r).prod())
        ann_vol = r.std() * np.sqrt(252)
        sharpe = (r.mean() * 252) / ann_vol if ann_vol > 0 else float("nan")
        curve = (1 + r).cumprod()
        max_drawdown = float((curve / curve.cummax() - 1).min())
        rows.append({
            "strategy": col,
            "mean_daily_%": round(r.mean() * 100, 4),
            "ann_return_%": round((growth ** (252 / len(r)) - 1) * 100, 2),
            "ann_vol_%": round(ann_vol * 100, 2),
            "sharpe": round(sharpe, 2),
            "max_drawdown_%": round(max_drawdown * 100, 2),
            "total_growth_x": round(growth, 3),
        })
    return pd.DataFrame(rows).set_index("strategy")
