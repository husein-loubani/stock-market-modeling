"""
Statistical inference helpers: hypothesis tests, confidence intervals, and the
stationarity test used in the time-series EDA.

Each test delegates the statistic, the p-value, and the interval to scipy or
statsmodels rather than deriving them by hand, so the reported numbers follow
the libraries' specifications instead of a local reimplementation that could
drift from them.
"""

from __future__ import annotations

import pandas as pd
from scipy import stats

from stock_models.config import ALPHA, CONFIDENCE_LEVEL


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
    confidence interval share one specification; scipy derives the
    Welch-Satterthwaite degrees of freedom and the interval from that same
    result object. Levene's test is reported alongside as a diagnostic of the
    variance assumption, but it does not switch the test.
    """
    _, levene_p = stats.levene(group0, group1)

    result = stats.ttest_ind(group0, group1, equal_var=False)
    ci = result.confidence_interval(confidence_level=CONFIDENCE_LEVEL)

    return {
        "feature": feature_name,
        "H0": h0,
        "H1": h1,
        "n_group0": len(group0),
        "n_group1": len(group1),
        "mean_group0": round(group0.mean(), 6),
        "mean_group1": round(group1.mean(), 6),
        "mean_diff": round(group0.mean() - group1.mean(), 6),
        "levene_p": round(levene_p, 4),
        "t_statistic": round(result.statistic, 4),
        "df": round(float(result.df), 1),
        "p_value": round(result.pvalue, 6),
        "ci_low": round(ci.low, 6),
        "ci_high": round(ci.high, 6),
        "alpha": alpha,
        "reject_H0": result.pvalue < alpha,
    }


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
    a, b = series_a.loc[diff.index], series_b.loc[diff.index]

    result = stats.ttest_rel(a, b)
    ci = result.confidence_interval(confidence_level=CONFIDENCE_LEVEL)

    return {
        "feature": feature_name,
        "H0": h0,
        "H1": h1,
        "n_pairs": len(diff),
        "mean_a": round(a.mean(), 6),
        "mean_b": round(b.mean(), 6),
        "mean_diff": round(diff.mean(), 6),
        "t_statistic": round(result.statistic, 4),
        "p_value": round(result.pvalue, 6),
        "ci_low": round(ci.low, 6),
        "ci_high": round(ci.high, 6),
        "alpha": alpha,
        "reject_H0": result.pvalue < alpha,
    }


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
    """
    Two-proportion z-test from statsmodels, which pools the proportion under H0
    for the test statistic. The interval comes from confint_proportions_2indep,
    whose default Newcombe hybrid-score method behaves better than a plain Wald
    interval near the boundaries, so the interval is not simply the inverse of
    the pooled test and the two can disagree in edge cases.
    """
    from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

    z_stat, p_value = proportions_ztest([successes_a, successes_b], [n_a, n_b])
    ci_low, ci_high = confint_proportions_2indep(
        successes_a, n_a, successes_b, n_b, compare="diff", alpha=1 - CONFIDENCE_LEVEL
    )

    p_a, p_b = successes_a / n_a, successes_b / n_b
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
        "diff": round(p_a - p_b, 4),
        "z_statistic": round(z_stat, 4),
        "p_value": round(p_value, 6),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "alpha": alpha,
        "reject_H0": p_value < alpha,
    }


def phik_ticker_association(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Phi-k association between the categorical ticker and the numeric daily
    columns, which is the comparison a Pearson matrix cannot express at all:
    correlation needs two numeric series, so the identity of the stock has to
    sit outside it. Phi-k puts the categorical on the same [0, 1] scale, so
    "how much does knowing the ticker tell you about this quantity" becomes a
    number. Absolute return stands in for realized volatility, the quantity the
    EDA claims separates these stocks more sharply than direction does.
    """
    import phik  # noqa: F401  (registers the .phik_matrix DataFrame accessor)

    frame = panel.dropna(subset=["return"]).assign(abs_return=lambda d: d["return"].abs())
    cols = ["ticker", "return", "abs_return", "volume"]
    interval_cols = ["return", "abs_return", "volume"]

    matrix = frame[cols].phik_matrix(interval_cols=interval_cols)
    return (
        matrix.loc[interval_cols, ["ticker"]]
        .rename(columns={"ticker": "phik_vs_ticker"})
        .round(3)
        .sort_values("phik_vs_ticker", ascending=False)
    )


def adf_table(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Run the Augmented Dickey-Fuller test per ticker on the close price and on
    the daily log return. H0 of the ADF test is "the series has a unit root"
    (non-stationary); p below the significance level rejects it.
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
        print(f"  t-statistic    : {result['t_statistic']:.4f}  (Welch df={result['df']})")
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
