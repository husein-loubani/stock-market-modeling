# Data dictionary — daily stock panel

Source: Yahoo Finance via the `yfinance` package, downloaded once and cached as
one CSV per ticker in `data/raw/`. Prices are dividend- and split-adjusted
(`auto_adjust=True`).

## Raw columns (per ticker CSV)

| Column | Type | Description |
|--------|------|-------------|
| Date | datetime | Trading day |
| Open | float | Adjusted opening price (USD) |
| High | float | Adjusted intraday high (USD) |
| Low | float | Adjusted intraday low (USD) |
| Close | float | Adjusted closing price (USD) |
| Volume | int | Shares traded |

## Derived columns (long panel built by `stock_models.dataset.load_panel`)

| Column | Type | Description |
|--------|------|-------------|
| ticker | str | Stock symbol, one of the 10 in the universe |
| return | float | Simple daily return: close / previous close - 1 |
| log_return | float | Log daily return: ln(close) - ln(previous close) |

## Universe

| Ticker | Company | Sector | History starts |
|--------|---------|--------|----------------|
| AAPL | Apple | Tech | 2010-01-04 |
| MSFT | Microsoft | Tech | 2010-01-04 |
| AMZN | Amazon | Tech | 2010-01-04 |
| GOOGL | Alphabet | Tech | 2010-01-04 |
| META | Meta Platforms | Tech | 2012-05-18 (IPO) |
| NVDA | NVIDIA | Tech | 2010-01-04 |
| TSLA | Tesla | Auto/Tech | 2010-06-29 (IPO) |
| NFLX | Netflix | Media/Tech | 2010-01-04 |
| JPM | JPMorgan Chase | Financials | 2010-01-04 |
| V | Visa | Financials | 2010-01-04 |

## Task-specific derived data

| Object | Built by | Description |
|--------|----------|-------------|
| Forecast features | `features.add_model_features` | Lagged returns (1,2,3,5,10), rolling mean/std (5,21), volume change, distance from 52-week high, day of week, ticker; targets are next-day return and price |
| Survival episodes | `features.build_survival_episodes` | One episode every 5 trading days per stock; duration = trading days to the next 5%+ up-day, right-censored at data end (training episodes censored at the 2023-01-01 split) |
| Ranking relevance | `features.add_ranking_relevance` | Within each day, stocks ranked by realized next-day return; ranks 1-5 map to grades 4,3,2,1,1 and the rest 0 |
