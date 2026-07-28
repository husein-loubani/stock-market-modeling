"""
All Matplotlib / Seaborn visualization functions.

Design rules:
  - Every function returns a Figure without calling plt.show().
  - apply_global_style() sets project-wide aesthetics; call once at notebook start.
  - No hardcoded colors: palettes come from stock_models.config.
  - Axes always carry title, x-label, and y-label.
  - In model comparisons, only the best performer is highlighted; the rest
    stay muted so the chart reads at a glance.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from stock_models.config import (
    CMAP_DIV,
    CMAP_SEQ,
    PALETTE_ACCENT,
    PALETTE_LIST,
    PALETTE_PRIMARY,
    TICKER_COLORS,
    TICKERS,
)


def apply_global_style() -> None:
    """Apply project-wide Matplotlib/Seaborn styling. Call once at notebook start."""
    sns.set_theme(style="whitegrid", palette=PALETTE_LIST, font_scale=1.05)
    plt.rcParams.update({
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E8E8E8",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "font.size": 11,
    })


def save_figure(fig: Figure, name: str, figures_dir) -> None:
    """Save a figure to figures_dir as PNG at 150 dpi."""
    from pathlib import Path

    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(figures_dir) / f"{name}.png", dpi=150, bbox_inches="tight")


def plot_normalized_prices(panel: pd.DataFrame) -> Figure:
    """
    Every stock indexed to 100 at its own first trading day, on a log axis.
    Normalizing removes the price-level differences; the log axis keeps a
    10x and a 100x grower readable on the same chart.
    """
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for ticker in TICKERS:
        g = panel[panel["ticker"] == ticker].sort_values("date")
        norm = g["close"] / g["close"].iloc[0] * 100
        ax.plot(g["date"], norm, label=ticker, color=TICKER_COLORS[ticker], lw=1.2)
    ax.set_yscale("log")
    ax.set_title("Growth of 100 invested at each stock's first trading day", fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Index level (log scale, start = 100)")
    ax.legend(ncol=5, fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig


def plot_return_distributions(panel: pd.DataFrame) -> Figure:
    """
    Daily return histograms per stock with a matched normal curve overlaid.
    The systematic mismatch in the tails is the classic fat-tails feature of
    equity returns.
    """
    from scipy import stats as sp_stats

    fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True)
    for ax, ticker in zip(axes.flatten(), TICKERS):
        r_full = panel.loc[panel["ticker"] == ticker, "return"].dropna()
        kurt = sp_stats.kurtosis(r_full)  # on the FULL series; trimming would hide the tails
        r = r_full[r_full.abs() < 0.15]  # trim only the displayed bins for readability
        ax.hist(r, bins=80, density=True, color=TICKER_COLORS[ticker], alpha=0.65)
        x = np.linspace(r.min(), r.max(), 200)
        ax.plot(x, sp_stats.norm.pdf(x, r.mean(), r.std()), "k--", lw=1)
        ax.set_title(f"{ticker}  (kurt={kurt:.1f})", fontsize=10)
        ax.set_xlabel("Daily return")
    axes[0, 0].set_ylabel("Density")
    axes[1, 0].set_ylabel("Density")
    fig.suptitle("Daily return distributions vs a normal fit (dashed)", fontsize=13, y=1.02)
    fig.tight_layout()
    return fig


def plot_rolling_volatility(panel: pd.DataFrame, window: int = 21) -> Figure:
    """Annualized rolling volatility; market-wide stress periods stand out."""
    fig, ax = plt.subplots(figsize=(12, 5))
    for ticker in TICKERS:
        g = panel[panel["ticker"] == ticker].sort_values("date")
        vol = g["log_return"].rolling(window).std() * np.sqrt(252) * 100
        ax.plot(g["date"], vol, label=ticker, color=TICKER_COLORS[ticker], lw=0.9, alpha=0.85)
    ax.set_title(f"Rolling {window}-day volatility, annualized", fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Volatility (% per year)")
    ax.legend(ncol=5, fontsize=9)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(panel: pd.DataFrame) -> Figure:
    """Pearson correlation of daily returns across the ten stocks."""
    wide = panel.pivot_table(index="date", columns="ticker", values="return")[TICKERS]
    corr = wide.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap=CMAP_DIV, center=0, vmin=-1, vmax=1, ax=ax,
        linewidths=0.6, linecolor="white",
        annot_kws={"size": 9, "weight": "bold"},
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
    )
    ax.set_title("Correlation of daily returns", fontsize=12, pad=12)
    fig.tight_layout()
    return fig


def plot_phik_heatmap(panel: pd.DataFrame) -> Figure:
    """
    Phi-k association of daily returns across the ten stocks.

    Pearson measures linear co-movement only, and return relationships are not
    linear: two stocks can be close to uncorrelated on ordinary days and fall
    together in a sell-off, which is precisely the dependence that matters for
    a portfolio. Phi-k bins each pair into a contingency table and derives the
    association from chi-square, so it registers that tail behavior. It is
    bounded to [0, 1] with no sign, so it answers "how strongly are these two
    related" rather than "in which direction", and the gap against the Pearson
    panel is the nonlinear share Pearson cannot see.
    """
    import phik  # noqa: F401  (registers the .phik_matrix DataFrame accessor)

    wide = panel.pivot_table(index="date", columns="ticker", values="return")[TICKERS]
    # Complete cases only, so every pair is measured over identical dates; the
    # window therefore starts at the last IPO in the basket.
    wide = wide.dropna()
    corr = wide.phik_matrix(interval_cols=list(wide.columns))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap=CMAP_SEQ, vmin=0, vmax=1, ax=ax,
        linewidths=0.6, linecolor="white",
        annot_kws={"size": 9, "weight": "bold"},
        cbar_kws={"shrink": 0.8, "label": "phi-k (0 = independent, 1 = fully dependent)"},
    )
    ax.set_title(
        f"Phi-k association of daily returns  (n={len(wide):,} shared trading days)",
        fontsize=12, pad=12,
    )
    fig.tight_layout()
    return fig


def plot_decomposition(panel: pd.DataFrame, ticker: str) -> Figure:
    """
    Seasonal decomposition of one stock's monthly average close (period=12).
    Equity prices are trend-dominated; the seasonal component is tiny, which
    is itself the finding.
    """
    from statsmodels.tsa.seasonal import seasonal_decompose

    g = panel[panel["ticker"] == ticker].set_index("date").sort_index()
    monthly = g["close"].resample("ME").mean().dropna()
    dec = seasonal_decompose(monthly, model="multiplicative", period=12)

    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    for ax, (part, series) in zip(
        axes,
        [("Observed", dec.observed), ("Trend", dec.trend),
         ("Seasonal", dec.seasonal), ("Residual", dec.resid)],
    ):
        ax.plot(series.index, series.values, color=PALETTE_PRIMARY, lw=1.1)
        ax.set_ylabel(part)
    axes[0].set_title(f"{ticker}: seasonal decomposition of monthly close", fontsize=12)
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    return fig


def plot_acf_pacf(panel: pd.DataFrame, ticker: str, lags: int = 40) -> Figure:
    """
    Box-Jenkins diagnostic panel for one stock: ACF (top row) and PACF (bottom
    row) of the close price (left) and the daily log return (right). The price
    is extremely persistent at every lag, while the return is close to white
    noise, which is why models predict returns rather than raw prices. The
    return PACF is the panel that justifies the AR order: any spike there is the
    thin slice of next-day dependence ARIMA can actually use.
    """
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    g = panel[panel["ticker"] == ticker].sort_values("date")
    price = g["close"].dropna()
    ret = g["log_return"].dropna()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    plot_acf(price, lags=lags, ax=axes[0, 0], color=PALETTE_PRIMARY)
    axes[0, 0].set_title(f"{ticker}: ACF of close price")
    plot_acf(ret, lags=lags, ax=axes[0, 1], color=PALETTE_ACCENT)
    axes[0, 1].set_title(f"{ticker}: ACF of daily log return")
    plot_pacf(price, lags=lags, ax=axes[1, 0], color=PALETTE_PRIMARY, method="ywm")
    axes[1, 0].set_title(f"{ticker}: PACF of close price")
    plot_pacf(ret, lags=lags, ax=axes[1, 1], color=PALETTE_ACCENT, method="ywm")
    axes[1, 1].set_title(f"{ticker}: PACF of daily log return")
    for ax in axes.ravel():
        ax.set_xlabel("Lag (days)")
        ax.set_ylabel("Correlation")
    fig.tight_layout()
    return fig


def plot_forecast_metric(metrics: pd.DataFrame, metric: str = "mape_%") -> Figure:
    """
    Model comparison on one metric, averaged across stocks; the best (lowest)
    model is highlighted, the rest muted.
    """
    avg = metrics.groupby("model")[metric].mean().sort_values()
    best = avg.index[0]
    colors = [PALETTE_PRIMARY if m == best else "#C9C9C9" for m in avg.index]

    fig, ax = plt.subplots(figsize=(9, 0.6 * len(avg) + 1.5))
    ax.barh(avg.index[::-1], avg.values[::-1],
            color=colors[::-1], edgecolor="white")
    for i, (name, v) in enumerate(zip(avg.index[::-1], avg.values[::-1])):
        label = f"{v:.3f}" + ("  (best)" if name == best else "")
        weight = "bold" if name == best else "normal"
        ax.text(v + avg.max() * 0.01, i, label, va="center", fontsize=9, fontweight=weight)
    ax.set_xlabel(f"Mean {metric} across the 10 stocks")
    ax.set_ylabel("")
    ax.set_title(f"Forecast comparison: average {metric}", fontsize=12)
    fig.tight_layout()
    return fig


def plot_forecast_sample(
    test: pd.DataFrame, predictions: dict[str, pd.Series],
    ticker: str, models: list[str], last_n: int = 120,
) -> Figure:
    """Actual vs predicted next-day close for one stock's last_n test days."""
    mask = test["ticker"] == ticker
    sub = test[mask].sort_values("date").tail(last_n)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sub["date"], sub["target_price"], color="black", lw=1.6, label="Actual")
    for name, color in zip(models, [PALETTE_PRIMARY, PALETTE_ACCENT, "#55A868"]):
        ax.plot(sub["date"], predictions[name][sub.index], lw=1.0, alpha=0.9,
                label=name, color=color)
    ax.set_title(f"{ticker}: actual vs predicted next-day close (last {last_n} test days)",
                 fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_arima_intervals(interval_frame: pd.DataFrame, ticker: str) -> Figure:
    """One-step-ahead ARIMA forecasts with a 95% prediction interval band."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(interval_frame["date"], interval_frame["actual"],
            color="black", lw=1.4, label="Actual")
    ax.plot(interval_frame["date"], interval_frame["forecast"],
            color=PALETTE_ACCENT, lw=1.1, label="ARIMA forecast")
    ax.fill_between(interval_frame["date"], interval_frame["lower"],
                    interval_frame["upper"], color=PALETTE_ACCENT, alpha=0.18,
                    label="95% prediction interval")
    ax.set_title(f"{ticker}: ARIMA one-step-ahead forecasts with 95% intervals",
                 fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_km_curves(curves: dict) -> Figure:
    """Kaplan-Meier curves per stock: P(no 5%+ up-day yet) over trading days."""
    fig, ax = plt.subplots(figsize=(11, 6))
    for ticker, kmf in curves.items():
        kmf.plot_survival_function(ax=ax, ci_show=False,
                                   color=TICKER_COLORS[ticker], lw=1.4)
    ax.set_title("Kaplan-Meier: probability the next 5%+ up-day has not happened yet",
                 fontsize=12)
    ax.set_xlabel("Trading days since episode start")
    ax.set_ylabel("Survival probability")
    ax.set_xlim(0, 250)
    ax.legend(ncol=5, fontsize=9)
    fig.tight_layout()
    return fig


def plot_cindex_heatmap(cindex: pd.DataFrame) -> Figure:
    """C-index per stock per model; the per-model average row sits on top."""
    pivot = cindex.pivot(index="model", columns="ticker", values="c_index")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(11, 3.2))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn", center=0.5,
                vmin=0.35, vmax=0.75, linewidths=0.5, linecolor="white",
                cbar_kws={"label": "C-index"}, ax=ax)
    ax.set_title("Concordance index per stock (0.5 = random ordering)", fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def plot_ranking_metrics(metric_rows: dict[str, dict]) -> Figure:
    """
    NDCG@k / Precision@k / MRR per ranking approach; within each metric the
    best approach is highlighted.
    """
    frame = pd.DataFrame(metric_rows).T.drop(columns="days")
    fig, axes = plt.subplots(1, len(frame.columns), figsize=(13, 3.6), sharey=False)
    for ax, metric in zip(axes, frame.columns):
        vals = frame[metric].sort_values()
        best = vals.index[-1]
        colors = [PALETTE_PRIMARY if m == best else "#C9C9C9" for m in vals.index]
        ax.barh(vals.index, vals.values, color=colors, edgecolor="white")
        for i, v in enumerate(vals.values):
            ax.text(v + vals.max() * 0.01, i, f"{v:.3f}", va="center", fontsize=9)
        ax.set_title(metric, fontsize=11)
        ax.set_xlim(0, vals.max() * 1.18)
    fig.suptitle("Ranking quality on test days (higher is better)", fontsize=13, y=1.05)
    fig.tight_layout()
    return fig


def plot_backtest(daily: pd.DataFrame) -> Figure:
    """Cumulative growth of 1 unit for each ranking-driven strategy."""
    cum = (1 + daily).cumprod()
    fig, ax = plt.subplots(figsize=(12, 5))
    styles = {"top1": (PALETTE_ACCENT, 1.4), "top3": (PALETTE_PRIMARY, 1.4),
              "equal_weight": ("#8C8C8C", 1.2)}
    labels = {"top1": "Model top-1 pick", "top3": "Model top-3 (equal weight)",
              "equal_weight": "All 10 stocks (equal weight)"}
    for col in cum.columns:
        color, lw = styles.get(col, (PALETTE_PRIMARY, 1.2))
        ax.plot(cum.index, cum[col], label=labels.get(col, col), color=color, lw=lw)
    ax.set_title("Backtest: growth of 1 unit following the daily ranking", fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative growth (x)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig
