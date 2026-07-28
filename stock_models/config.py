"""
Global constants, tickers, date ranges, feature parameters, and palettes for
the Stock Market Modeling project.

Every magic number and string lives here so the notebook carries no hardcoded
literals and a change propagates to every cell at once.
"""

RANDOM_SEED = 42

ALPHA = 0.05
CONFIDENCE_LEVEL = 0.95

# The brief names the first five; the rest are large caps chosen to add
# cross-sector contrast (JPM and V are financials, so the basket is not all tech).
TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "NFLX", "JPM", "V"]

START_DATE = "2010-01-01"
SPLIT_DATE = "2023-01-01"   # train < split, test >= split (chronological)

EVENT_THRESHOLD = 0.05      # >= 5% simple daily gain defines the survival event
EPISODE_SPACING = 5         # start a new survival episode every N trading days

RETURN_LAGS = [1, 2, 3, 5, 10]
ROLLING_WINDOWS = [5, 21]
VOL_WINDOW = 21             # one trading month
MOMENTUM_WINDOW = 21
HIGH_LOOKBACK = 252         # one trading year, for distance-from-high

# Graded relevance for NDCG: within each day, the realized next-day return rank
# maps to grades, so the best stock of the day carries the most weight.
RELEVANCE_GRADES = {1: 4, 2: 3, 3: 2, 4: 1, 5: 1}   # ranks 6-10 get grade 0
NDCG_K = 3

PALETTE_PRIMARY = "#4C72B0"
PALETTE_ACCENT = "#DD8452"
PALETTE_LIST = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
                "#CCB974", "#64B5CD", "#8C8C8C", "#937860", "#DA8BC3"]
TICKER_COLORS = dict(zip(TICKERS, PALETTE_LIST))
CMAP_DIV = "RdBu_r"
CMAP_SEQ = "Blues"          # phi-k is bounded to [0, 1], so it needs a sequential map

LGBM_FORECAST_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}

LGBM_RANKER_PARAMS = {
    "objective": "lambdarank",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 30,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}

RSF_PARAMS = {
    "n_estimators": 200,
    "min_samples_leaf": 30,
    "max_features": "sqrt",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

GBSA_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "random_state": RANDOM_SEED,
}

# ARIMA order is selected by AIC on a reference stock in the notebook and then
# applied unchanged to every stock ("the same model for all stocks").
ARIMA_REFERENCE_TICKER = "AAPL"
ARIMA_GRID = [(p, 1, q) for p in range(3) for q in range(3)]

# Ljung-Box horizons for the ARIMA residual check: roughly two trading weeks,
# a month, and a quarter, so short and slow autocorrelation both get a look.
LJUNG_BOX_LAGS = (10, 21, 63)
