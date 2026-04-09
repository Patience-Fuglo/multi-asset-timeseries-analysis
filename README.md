# 📊 Multi-Asset Financial Time Series Analysis & Portfolio Insights

A structured financial analytics pipeline built with NumPy and Pandas — ingesting raw dollar-formatted stock price CSVs, cleaning and aligning a 10-asset time series, computing returns, rolling statistics, and constructing an equal-weight portfolio with cumulative return tracking.

---

## 🧩 Project Overview

Working with real financial data means dealing with messy inputs: dollar-sign prefixes, comma-formatted numbers, misaligned date indices, and object-typed price columns. This project builds a complete data-to-insights pipeline that handles all of it — from raw CSV ingestion through to portfolio construction and visualisation.

The project is structured as 10 sequential tasks, each adding a layer to the analytical pipeline. Where [Project 4](../stock-returns-statistical-analysis) focused on hypothesis testing and statistical inference, this project focuses on **time series engineering** — normalisation, rolling windows, exponential smoothing, matrix-based portfolio construction, and cross-asset alignment.

---

## 🎯 What It Does

| Task | Description |
|---|---|
| **1. Load & Inspect** | Ingest 10 individual CSVs via `globals()` loop, concatenate into a DatetimeIndex DataFrame |
| **2. Clean Missing Values** | Forward-fill → backward-fill → dropna pipeline for time series gaps |
| **3. Normalise Prices** | NumPy broadcasting: `prices / prices[0]` — puts all 10 assets on a common scale |
| **4. Compute Returns** | Simple returns (`.pct_change()`) and log returns (`np.log(df/df.shift(1))`) |
| **5. Statistical Summary** | Per-asset mean return and volatility (daily std) |
| **6. Rolling Statistics** | 20-day rolling mean (trend) and 20-day rolling std (realised volatility) |
| **7. Correlation & Covariance** | Price-level and return-level correlation heatmaps + covariance matrix |
| **8. Time Series Alignment** | Explicit `.dropna()` alignment for multi-asset comparison |
| **9. Portfolio Construction** | Equal-weight portfolio via NumPy dot product; cumulative return via `.cumprod()` |
| **10. Visualisation** | Normalised prices, EWM, portfolio cumulative return |

---

## 📦 Dataset

- **Source:** Kaggle — All Stocks dataset (daily OHLCV)
- **Tickers:** AMD, AMZN, AAPL, CSCO, META, MSFT, NFLX, QCOM, SBUX, TSLA
- **Period:** April 3, 2024 → April 2, 2025 (251 trading days)
- **Raw format:** Dollar-sign prefixed strings (`$223.89`) — stripped and cast to `float64` before analysis

---

## 🗂️ Project Structure

```
multi-asset-timeseries-analysis/
│
├── Multi-Asset_Financial_Time_Series_Analysis.ipynb
└── README.md
```

---

## 🔧 Technical Stack

| Library | Purpose |
|---|---|
| `pandas` | CSV ingestion, DatetimeIndex, `.pct_change()`, `.rolling()`, `.ewm()`, `.corr()`, `.cov()` |
| `numpy` | Broadcasting for normalisation, log return formula, weight vector, `.dot()` for portfolio |
| `matplotlib` | Time series plots, cumulative return chart |
| `seaborn` | Correlation and covariance heatmaps |

---

## 📐 Methodology

### Data Ingestion & Cleaning

Raw CSVs are loaded dynamically using `globals()` — each ticker gets its own named DataFrame without repetitive manual assignment. All DataFrames are then concatenated along the column axis into a single aligned price matrix.

The `Close/Last` column arrives as `object` dtype with dollar-sign prefixes:

```python
df = df.astype(str)
df = df.apply(lambda x: x.str.replace('$', '').str.replace(',', ''))
df = df.astype(float)
```

After cleaning: 251 rows × 10 columns, all `float64`, zero nulls. A forward-fill → backward-fill → dropna chain guards against any gaps introduced by non-trading days across different exchanges.

### Price Normalisation via NumPy Broadcasting

```python
prices = df.values                   # (251, 10) NumPy array
normalized_prices = prices / prices[0]  # broadcasting divides every row by row 0
```

This single line — no loop, no apply — normalises all 10 price series to a common base of 1.0 at the start date, enabling direct visual comparison of relative performance regardless of absolute price level.

### Return Construction

Both return types computed across all 10 assets simultaneously:

```python
simple_return = df.pct_change()              # R_t = (P_t - P_{t-1}) / P_{t-1}
log_return    = np.log(df / df.shift(1))     # r_t = ln(P_t / P_{t-1})
```

### Statistical Summary of Returns

Per-asset mean daily return and daily volatility across the 250-day window:

| Ticker | Mean Daily Return | Daily Volatility |
|---|---|---|
| AMD | +0.00267 | 0.02930 |
| AMZN | −0.00012 | 0.01827 |
| AAPL | −0.00099 | 0.01550 |
| CSCO | −0.00088 | 0.01186 |
| META | −0.00036 | 0.02032 |

AMD was the only name in the basket with a positive mean daily return over the period. CSCO had the lowest realised volatility — consistent with its mature, lower-beta profile. TSLA and AMD had the highest daily volatility, reflecting their high-beta semiconductor and EV exposures.

### Rolling Statistics (20-Day Window)

```python
ma_20  = df.rolling(window=20).mean()   # 20-day moving average (trend)
vol_20 = df.rolling(window=20).std()    # 20-day realised volatility
```

The 20-day rolling window is standard in technical analysis (approximately one trading month). The volatility series reveals **volatility clustering** — periods of elevated uncertainty followed by calm — visible in both AMD and AMZN.

### Exponential Weighted Moving Average

```python
ewm = df.ewm(span=20).mean()
```

EWM with `span=20` gives more weight to recent prices than a simple moving average, making it more responsive to regime changes. Applied across all 10 assets and plotted for AMD vs MSFT to compare trend behaviour.

### Correlation & Covariance

Two correlation matrices are computed and visualised:

**Price-level correlation** — captures structural co-movement in levels (tends to be high across all tech names due to shared macro exposure).

**Return-level correlation** — captures day-to-day co-movement, more meaningful for portfolio construction. Key observations from the return correlation matrix:
- AMD–TSLA and AMD–QCOM show the highest pairwise return correlations (semiconductor sector overlap)
- CSCO shows the weakest correlations across the basket — best marginal diversification benefit
- SBUX is relatively uncorrelated with pure-tech names — different sector dynamics

The full covariance matrix is also computed (`simple_return.cov()`), which serves as the input to mean-variance optimisation (Markowitz framework).

### Equal-Weight Portfolio Construction

```python
weights = np.ones(len(df.columns)) / len(df.columns)   # 10% each
portfolio_return     = simple_return.dot(weights)        # weighted daily return
portfolio_cum_return = (1 + portfolio_return).cumprod()  # cumulative growth of $1
```

The portfolio is constructed entirely using matrix operations — no loops. `simple_return.dot(weights)` is a matrix-vector product that computes the daily weighted average return in a single operation. Cumulative return is then computed via `(1 + r).cumprod()`, the standard compounding formula.

The portfolio cumulative return shows the equal-weight basket starting below 1.0 (drawdown from April 2025 opening levels), with an intra-period recovery driven by the semiconductor names.

---

## 📊 Key Outputs

- **Normalised price chart** — relative performance of all 10 names on a common base
- **20-day rolling mean and volatility** — trend and risk regime over the year
- **EWM chart** — smoother trend signal with recency bias
- **Return correlation heatmap** — cross-asset dependence structure for portfolio construction
- **Portfolio cumulative return** — growth of $1 invested equally across all 10 names

---

## 🧠 Concepts Demonstrated

| Concept | Implementation |
|---|---|
| Dynamic CSV ingestion | `globals()` loop — 10 files in 3 lines |
| Dollar-formatted data cleaning | `str.replace` + `astype(float)` via `apply` |
| NumPy broadcasting | `prices / prices[0]` — no loop normalisation |
| Log vs simple returns | `pct_change()` vs `np.log(df/df.shift(1))` |
| Rolling window statistics | 20-day rolling mean and std on price series |
| Exponential weighted smoothing | `df.ewm(span=20).mean()` |
| Portfolio construction | `np.dot()` with equal-weight vector |
| Cumulative return compounding | `(1 + r).cumprod()` |
| Correlation vs covariance | Both computed at price level and return level |
| Time series alignment | `.dropna()` across multi-asset subsets |

---

## 🚀 How to Run

**Requirements:**
```
pandas numpy matplotlib seaborn
```

```bash
pip install pandas numpy matplotlib seaborn
```

1. Clone the repo and open the notebook in Jupyter or Google Colab
2. Mount Google Drive or update `path` to your local data directory
3. Place the 10 ticker CSV files from the Kaggle All Stocks dataset in the data folder
4. Run all cells top to bottom

---

## 📌 Context

Fifth project in an intensive Python for Finance series. Sits alongside [Project 4](../stock-returns-statistical-analysis) which uses the same dataset for statistical inference — this project focuses instead on the **engineering side**: building the full time series pipeline, constructing a portfolio with NumPy matrix operations, and producing the visualisations that underpin investment reporting. Together the two projects cover both the analytical and the infrastructural work that quantitative analysts and data engineers do with market data.
