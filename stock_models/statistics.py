"""
statistics.py
-------------
Statistical inference helpers: hypothesis tests, confidence intervals, and the
stationarity test used in the time-series EDA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from stock_models.config import ALPHA, CONFIDENCE_LEVEL

# ── Two-sample t-test (Welch) ────────────────────────────────────────────────

def two_sample_ttest(
    group0: pd.Series,
    group1: pd.Series,
    feature_name: str,
    h0: str,
    h1: str,
    alpha: float = ALPHA,
) -> dict:
    """
    Independent two-sample Welch's t-test.

    The Welch form (unequal variances) is always used, so the p-value and the
    confidence interval below share one specification. Levene's test is
    reported alongside as a diagnostic of the variance assumption, but it does
    not switch the test.
    """
    levene_stat, levene_p = stats.levene(group0, group1)

    t_stat, p_value = stats.ttest_ind(group0, group1, equal_var=False)

    n0, n1 = len(group0), len(group1)
    mean_diff = group0.mean() - group1.mean()
    se_diff = np.sqrt(group0.var(ddof=1) / n0 + group1.var(ddof=1) / n1)
    df_denom = (
        (group0.var(ddof=1) / n0 + group1.var(ddof=1) / n1) ** 2
        / (
            (group0.var(ddof=1) / n0) ** 2 / (n0 - 1)
            + (group1.var(ddof=1) / n1) ** 2 / (n1 - 1)
        )
    )
    t_crit = stats.t.ppf((1 + CONFIDENCE_LEVEL) / 2, df=df_denom)

    return {
        "feature": feature_name,
        "H0": h0,
        "H1": h1,
        "n_group0": n0,
        "n_group1": n1,
        "mean_group0": round(group0.mean(), 6),
        "mean_group1": round(group1.mean(), 6),
        "mean_diff": round(mean_diff, 6),
        "levene_p": round(levene_p, 4),
        "t_statistic": round(t_stat, 4),
        "p_value": round(p_value, 6),
        "ci_low": round(mean_diff - t_crit * se_diff, 6),
        "ci_high": round(mean_diff + t_crit * se_diff, 6),
        "alpha": alpha,
        "reject_H0": p_value < alpha,
    }


# ── Paired t-test ────────────────────────────────────────────────────────────

def paired_ttest(
    series_a: pd.Series,
    series_b: pd.Series,
    feature_name: str,
    h0: str,
    h1: str,
    alpha: float = ALPHA,
) -> dict:
    """
    Paired t-test on aligned observations (here: two stocks' returns on the
    same dates). Pairing by date removes the market-wide component both stocks
    share, which makes the comparison sharper than an unpaired test.
    """
    diff = (series_a - series_b).dropna()
    n = len(diff)
    t_stat, p_value = stats.ttest_rel(series_a.loc[diff.index], series_b.loc[diff.index])
    se = diff.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf((1 + CONFIDENCE_LEVEL) / 2, df=n - 1)

    return {
        "feature": feature_name,
        "H0": h0,
        "H1": h1,
        "n_pairs": n,
        "mean_a": round(series_a.loc[diff.index].mean(), 6),
        "mean_b": round(series_b.loc[diff.index].mean(), 6),
        "mean_diff": round(diff.mean(), 6),
        "t_statistic": round(t_stat, 4),
        "p_value": round(p_value, 6),
        "ci_low": round(diff.mean() - t_crit * se, 6),
        "ci_high": round(diff.mean() + t_crit * se, 6),
        "alpha": alpha,
        "reject_H0": p_value < alpha,
    }


# ── Two-proportion z-test ─────────────────────────────────────────────────────

def two_proportion_ztest(
    successes_a: int,
    n_a: int,
    successes_b: int,
    n_b: int,
    group_a_name: str,
    group_b_name: str,
    feature_name: str,
    h0: str,
    h1: str,
    alpha: float = ALPHA,
) -> dict:
    """Two-proportion z-test using a pooled standard error under H0."""
    p_a = successes_a / n_a
    p_b = successes_b / n_b
    p_pool = (successes_a + successes_b) / (n_a + n_b)

    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z_stat = (p_a - p_b) / se_pool
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    z_crit = stats.norm.ppf((1 + CONFIDENCE_LEVEL) / 2)
    se_unpooled = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    diff = p_a - p_b

    return {
        "feature": feature_name,
        "H0": h0,
        "H1": h1,
        "group_a": group_a_name,
        "group_b": group_b_name,
        "n_a": n_a,
        "n_b": n_b,
        "p_a": round(p_a, 4),
        "p_b": round(p_b, 4),
        "diff": round(diff, 4),
        "z_statistic": round(z_stat, 4),
        "p_value": round(p_value, 6),
        "ci_low": round(diff - z_crit * se_unpooled, 4),
        "ci_high": round(diff + z_crit * se_unpooled, 4),
        "alpha": alpha,
        "reject_H0": p_value < alpha,
    }


# ── Stationarity (ADF) ───────────────────────────────────────────────────────

def adf_table(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Run the Augmented Dickey-Fuller test per ticker on the close price and on
    the daily log return. H0 of the ADF test is "the series has a unit root"
    (non-stationary); p < 0.05 rejects it.
    """
    from statsmodels.tsa.stattools import adfuller

    rows = []
    for ticker, g in panel.groupby("ticker"):
        series = g.sort_values("date")["close"].dropna()
        stat_lvl, p_lvl, *_ = adfuller(series)
        stat_ret, p_ret, *_ = adfuller(g.sort_values("date")["log_return"].dropna())
        rows.append({
            "ticker": ticker,
            "adf_price": round(stat_lvl, 3),
            "p_price": round(p_lvl, 4),
            "price_stationary": p_lvl < ALPHA,
            "adf_return": round(stat_ret, 3),
            "p_return": round(p_ret, 4),
            "return_stationary": p_ret < ALPHA,
        })
    return pd.DataFrame(rows).set_index("ticker")


# ── Pretty printer ────────────────────────────────────────────────────────────

def print_test_result(result: dict) -> None:
    """Pretty-print a hypothesis test result dictionary."""
    sep = "-" * 62
    print(sep)
    print(f"  Feature  : {result['feature']}")
    print(f"  H0       : {result['H0']}")
    print(f"  H1       : {result['H1']}")
    print(f"  alpha    : {result['alpha']}")
    print()
    if "n_pairs" in result:
        print(f"  Pairs          : {result['n_pairs']:,}")
        print(f"  Mean A         : {result['mean_a']:.6f}")
        print(f"  Mean B         : {result['mean_b']:.6f}")
        print(f"  Mean difference: {result['mean_diff']:.6f}")
        print(f"  t-statistic    : {result['t_statistic']:.4f}")
    elif "t_statistic" in result:
        print(f"  Levene p-value : {result['levene_p']}  "
              f"(diagnostic; the Welch form is always used)")
        print(f"  Group 0 mean   : {result['mean_group0']:.6f}  (n={result['n_group0']:,})")
        print(f"  Group 1 mean   : {result['mean_group1']:.6f}  (n={result['n_group1']:,})")
        print(f"  Difference     : {result['mean_diff']:.6f}")
        print(f"  t-statistic    : {result['t_statistic']:.4f}")
    elif "z_statistic" in result:
        print(f"  {result['group_a']} share : {result['p_a']:.4f}  (n={result['n_a']:,})")
        print(f"  {result['group_b']} share : {result['p_b']:.4f}  (n={result['n_b']:,})")
        print(f"  Difference        : {result['diff']:.4f}")
        print(f"  z-statistic       : {result['z_statistic']:.4f}")
    print(f"  p-value    : {result['p_value']:.6f}")
    if "ci_low" in result:
        print(f"  95% CI     : [{result['ci_low']}, {result['ci_high']}]")
    verdict = "REJECT H0" if result["reject_H0"] else "FAIL TO REJECT H0"
    print(f"\n  Verdict    : {verdict}")
    print(sep)
