# Comprehensive Tutorial: WorldQuant's 101 Formulaic Alphas

## Table of Contents

1. [Introduction](#1-introduction)
2. [Background: What Are Alpha Factors?](#2-background-what-are-alpha-factors)
3. [The 101 Formulaic Alphas Paper](#3-the-101-formulaic-alphas-paper)
4. [Repository Structure and Prerequisites](#4-repository-structure-and-prerequisites)
5. [Data Preparation Pipeline](#5-data-preparation-pipeline)
6. [Understanding the Building Blocks](#6-understanding-the-building-blocks)
7. [Implementing Alpha Factors: Walkthrough](#7-implementing-alpha-factors-walkthrough)
8. [Evaluating Alpha Quality](#8-evaluating-alpha-quality)
9. [End-to-End Workflow](#9-end-to-end-workflow)
10. [Key Takeaways and Next Steps](#10-key-takeaways-and-next-steps)

---

## 1. Introduction

This tutorial walks you through the implementation and evaluation of **WorldQuant's 101 Formulaic Alphas** as presented in this repository. The implementation is found in the notebook at:

```
24_alpha_factor_library/03_101_formulaic_alphas.ipynb
```

It is based on the paper ["101 Formulaic Alphas"](https://arxiv.org/pdf/1601.00991.pdf) by Zura Kakushadze (2016), which presents **real-life quantitative trading factors** used in production at WorldQuant, with average holding periods of 0.6–6.4 days.

> "An alpha is a combination of mathematical expressions, computer source code, and configuration
> parameters that can be used, in combination with historical data, to make predictions about
> future movements of various financial instruments."
>
> — *Finding Alphas: A Quantitative Approach to Building Trading Strategies*, Igor Tulchinsky, 2019

---

## 2. Background: What Are Alpha Factors?

### The Concept

**Alpha** is the portion of an asset's return that is **not explained** by exposure to a benchmark (like the S&P 500). Alpha factors are transformations of market, fundamental, and alternative data that contain **predictive signals** — they aim to capture risks that drive asset returns.

### Categories of Alpha Factors

Alpha factors can be organized by the underlying risk they represent:

| Category | Description | Example Metrics |
|:---------|:------------|:----------------|
| **Value vs Growth** | Stocks cheap relative to fundamentals | P/E ratio, P/B ratio |
| **Momentum** | Stocks trending in a direction | 12-month returns, relative strength |
| **Volatility** | Exposure to price fluctuations | Historical volatility, beta |
| **Liquidity** | How easily an asset can be traded | Bid-ask spread, turnover ratio |
| **Quality** | Financial health of the company | ROE, debt-to-equity |
| **Sentiment** | Market participants' views | Short interest, analyst ratings |

### From Factors to Trading

The workflow is:
1. **Design** alpha factors from raw data (feature engineering)
2. **Evaluate** their predictive power (information coefficient, mutual information)
3. **Combine** multiple alphas into a composite signal
4. **Backtest** the resulting trading strategy
5. **Deploy** in production with proper risk management

---

## 3. The 101 Formulaic Alphas Paper

### Context

[WorldQuant](https://www.worldquant.com/) is a crowd-sourced quantitative investment fund that maintains a virtual research center where quants worldwide compete to identify alphas. The 2016 paper by Kakushadze formalizes 101 such alphas, **80% of which were used in a real-world trading system** at the time of publication.

### Key Characteristics

- **Short holding periods**: Average 0.6–6.4 days (these are short-term signals)
- **Formulaic expression**: Each alpha is a mathematical expression using a standard set of operators
- **Data-driven**: Uses only price, volume, and basic fundamental data — no proprietary datasets
- **Composable**: Alphas are designed to be combined (not used individually) into a portfolio strategy

### The Alpha Expression Language

The paper defines a **domain-specific language (DSL)** with three categories of operations:

1. **Cross-sectional functions** — operate across stocks at a single point in time
2. **Time-series functions** — operate across time for a single stock
3. **Mathematical operators** — standard arithmetic and logical operations

---

## 4. Repository Structure and Prerequisites

### Relevant Files

```
machine-learning-for-trading/
├── 04_alpha_factor_research/          # Chapter 4: Alpha factor fundamentals
│   ├── 01_feature_engineering.ipynb    #   Basic feature engineering
│   ├── 02_how_to_use_talib.ipynb      #   Technical indicators via TA-Lib
│   ├── 04_single_factor_zipline.ipynb #   Backtesting with Zipline
│   └── 06_performance_eval_alphalens.ipynb  # Alphalens evaluation
│
├── 24_alpha_factor_library/           # Appendix: Alpha Factor Library
│   ├── 01_sample_selection.ipynb      #   Data preparation & sample selection
│   ├── 02_common_alpha_factors.ipynb  #   TA-Lib based alpha factors
│   ├── 03_101_formulaic_alphas.ipynb  #   ★ THE 101 FORMULAIC ALPHAS ★
│   ├── 04_factor_evaluation.ipynb     #   Bivariate/multivariate evaluation
│   └── 05_alphalens_analysis.ipynb    #   Alphalens tearsheets
│
└── data/                              # Data directory
    └── assets.h5                      # Source market data (HDF5)
```

### Prerequisites

**Python libraries needed:**

```python
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
from talib import WMA  # TA-Lib for weighted moving average
```

**Data**: The Quandl WIKI price dataset, stored in `data/assets.h5`. It contains adjusted OHLCV data for US equities from 2007–2016.

---

## 5. Data Preparation Pipeline

Before computing alphas, you need to prepare the input data. This is handled in `01_sample_selection.ipynb`.

### Step 1: Load Raw Data

```python
DATA_STORE = Path('..', 'data', 'assets.h5')

with pd.HDFStore(DATA_STORE) as store:
    data = (store['quandl/wiki/prices']
            .loc[idx['2007':'2016', :],
                 ['adj_open', 'adj_high', 'adj_low', 'adj_close', 'adj_volume']]
            .dropna()
            .swaplevel()
            .sort_index()
            .rename(columns=lambda x: x.replace('adj_', '')))
    metadata = store['us_equities/stocks'].loc[:, ['marketcap', 'sector']]
```

This loads **adjusted** OHLCV data (split/dividend adjusted) for all available tickers from 2007–2016.

### Step 2: Select the Top 500 Most-Traded Stocks

To avoid illiquid stocks that would be impractical to trade:

```python
dv = data.close.mul(data.volume)  # dollar volume
top500 = (dv.groupby(level='date')
          .rank(ascending=False)
          .unstack('ticker')
          .dropna(thresh=8*252, axis=1)  # require 8+ years of data
          .mean()
          .nsmallest(500))
```

This selects 500 stocks with the highest average dollar volume, requiring at least 8 years of trading history.

### Step 3: Clean Outliers

```python
data['ret'] = data.groupby('ticker').close.pct_change()
data = data[data.ret.between(-1, 1)].drop('ret', axis=1)
```

Remove observations with daily returns exceeding ±100% (likely data errors).

### Step 4: Compute Returns

```python
# Historical returns at various horizons
T = [1, 2, 3, 4, 5, 10, 21, 42, 63, 126, 252]
for t in T:
    data[f'ret_{t:02}'] = by_ticker.close.pct_change(t)

# Forward 1-day return (the prediction target)
data['ret_fwd'] = by_ticker.ret_01.shift(-1)
```

### Step 5: Persist the Prepared Data

```python
data.to_hdf('data.h5', 'data/top500')
```

**Result**: A MultiIndex DataFrame with ~1.25M observations across 500 tickers and 2,517 trading days, containing OHLCV, returns, market cap, and sector data.

### Input Variables for the Alphas

The paper defines the following input variables:

| Variable | Description |
|:---------|:------------|
| `returns` | Daily close-to-close returns |
| `open, close, high, low, volume` | Standard daily price and volume data |
| `vwap` | Daily volume-weighted average price |
| `cap` | Market capitalization |
| `adv{d}` | Average daily dollar volume for the past `d` days |
| `IndClass` | Binary industry classification (GICS, BICS, NAICS, SIC, etc.) |

In the notebook, the data is **unstacked** into wide-format DataFrames (dates × tickers) for efficient cross-sectional computation:

```python
o = data.open.unstack('ticker')    # open prices: dates × tickers
h = data.high.unstack('ticker')    # high prices
l = data.low.unstack('ticker')     # low prices
c = data.close.unstack('ticker')   # close prices
v = data.volume.unstack('ticker')  # volume
r = data.returns.unstack('ticker') # returns

# Derived variables
vwap = o.add(h).add(l).add(c).div(4)  # approximate VWAP as average of OHLC
adv20 = v.rolling(20).mean()           # 20-day average daily volume
```

---

## 6. Understanding the Building Blocks

The 101 alphas are built from three categories of primitive operations. Understanding these is critical before reading the alpha expressions.

### 6.1 Cross-Sectional Functions

These operate **across all stocks at a single point in time** (i.e., along the columns).

#### `rank(x)` — Cross-Sectional Percentile Rank

```python
def rank(df):
    """Return the cross-sectional percentile rank.
    Args:
        df: tickers in columns, sorted dates in rows.
    Returns:
        pd.DataFrame: values ranked across columns, scaled to [0, 1]
    """
    return df.rank(axis=1, pct=True)
```

**What it does**: For each date, ranks all stocks from 0 to 1. A stock at the 90th percentile gets a rank of 0.9.

**Why it matters**: Ranking normalizes the data, making it robust to outliers and ensuring comparability across different time periods. Most alpha expressions use `rank()` extensively to convert raw values into relative positions.

#### `scale(x)` — Rescale to Unit Sum

```python
def scale(df):
    """Rescale so that sum(abs(x)) = 1 for each date."""
    return df.div(df.abs().sum(axis=1), axis=0)
```

**What it does**: Normalizes values so the absolute values sum to 1 across all stocks on each date. This effectively converts the alpha signal into portfolio weights.

#### `indneutralize(x, g)` — Industry Neutralization

Cross-sectionally demeans the signal within industry groups. This removes industry-level biases so the alpha captures stock-specific (idiosyncratic) signals rather than sector rotation.

### 6.2 Time-Series Functions

These operate **across time for each individual stock** (i.e., along the rows).

#### Lag and Difference

```python
def ts_lag(df, t=1):
    """Value t days ago."""
    return df.shift(t)

def ts_delta(df, period=1):
    """Today's value minus the value 'period' days ago."""
    return df.diff(period)
```

#### Rolling Aggregations

```python
def ts_sum(df, window=10):
    """Rolling sum over the past 'window' days."""
    return df.rolling(window).sum()

def ts_mean(df, window=10):
    """Rolling mean over the past 'window' days."""
    return df.rolling(window).mean()

def ts_weighted_mean(df, period=10):
    """Linearly-weighted moving average (recent days weighted more)."""
    return df.apply(lambda x: WMA(x, timeperiod=period))

def ts_std(df, window=10):
    """Rolling standard deviation."""
    return df.rolling(window).std()

def ts_product(df, window=10):
    """Rolling product over the past 'window' days."""
    return df.rolling(window).apply(np.prod)
```

#### Rolling Rank, Min, Max

```python
def ts_rank(df, window=10):
    """Rank of today's value relative to the past 'window' days."""
    return df.rolling(window).apply(lambda x: x.rank().iloc[-1])

def ts_min(df, window=10):
    """Rolling minimum."""
    return df.rolling(window).min()

def ts_max(df, window=10):
    """Rolling maximum."""
    return df.rolling(window).max()

def ts_argmax(df, window=10):
    """Which day (1-indexed) within the window had the max value."""
    return df.rolling(window).apply(np.argmax).add(1)

def ts_argmin(df, window=10):
    """Which day (1-indexed) within the window had the min value."""
    return df.rolling(window).apply(np.argmin).add(1)
```

#### Rolling Correlation and Covariance

```python
def ts_corr(x, y, window=10):
    """Rolling correlation between x and y."""
    return x.rolling(window).corr(y)

def ts_cov(x, y, window=10):
    """Rolling covariance between x and y."""
    return x.rolling(window).cov(y)
```

### 6.3 Standard Operators

```python
def log(df):
    return np.log1p(df)    # log(1 + x) to handle values near 0

def sign(df):
    return np.sign(df)     # -1, 0, or +1

def power(df, exp):
    return df.pow(exp)
```

The paper also uses standard arithmetic (`+`, `-`, `*`, `/`), comparison (`>`, `<`, `==`), and ternary operators (`x ? y : z`, implemented as `.where()` in pandas).

### 6.4 Key Design Patterns

Understanding how these primitives combine reveals recurring patterns:

| Pattern | Example | Intuition |
|:--------|:--------|:----------|
| **Ranked correlation** | `ts_corr(rank(x), rank(y), d)` | Spearman rank correlation — robust to outliers |
| **Change in correlation** | `ts_delta(ts_corr(...), d)` | Detecting regime changes in relationships |
| **Conditional signal** | `(condition) ? signal_a : signal_b` | Different behavior in different market states |
| **Ranked covariance** | `rank(ts_cov(rank(x), rank(y), d))` | Cross-sectional ranking of time-series co-movement |
| **Volume-price divergence** | `ts_corr(rank(volume), rank(close), d)` | When price and volume disagree |

---

## 7. Implementing Alpha Factors: Walkthrough

Let's walk through several representative alphas in increasing complexity.

### Alpha 001 — Conditional Volatility Momentum

**Formula:**
```
rank(ts_argmax(power(((returns < 0) ? ts_std(returns, 20) : close), 2.), 5))
```

**Implementation:**
```python
def alpha001(c, r):
    c[r < 0] = ts_std(r, 20)   # When returns are negative, use volatility
    return (rank(ts_argmax(power(c, 2), 5))
            .mul(-0.5)
            .stack().swaplevel())
```

**Interpretation**:
- When returns are negative, replace the close price with 20-day return volatility
- Square those values, then find which of the last 5 days had the maximum
- Rank across stocks
- The `* -0.5` makes it a **contrarian** signal: stocks where recent negative-return volatility peaked earlier (not today) rank higher

**Trading intuition**: This alpha captures **mean-reversion after volatility spikes** — if a stock's volatility peaked a few days ago rather than today, the worst may be over.

---

### Alpha 002 — Volume-Price Divergence

**Formula:**
```
-ts_corr(rank(ts_delta(log(volume), 2)), rank(((close - open) / open)), 6)
```

**Implementation:**
```python
def alpha002(o, c, v):
    s1 = rank(ts_delta(log(v), 2))        # Ranked 2-day change in log volume
    s2 = rank((c / o) - 1)                 # Ranked intraday return
    alpha = -ts_corr(s1, s2, 6)            # Negative 6-day rolling correlation
    return alpha.stack('ticker').swaplevel().replace([-np.inf, np.inf], np.nan)
```

**Interpretation**:
- Compute the 2-day change in log volume (acceleration in trading activity)
- Compute the intraday return (close vs open)
- Measure their 6-day rolling correlation
- **Negate** it: when volume acceleration and intraday returns are positively correlated, the alpha is negative (bearish)

**Trading intuition**: When increasing volume accompanies rising intraday prices, the move may be overextended. The negation bets on **reversal of volume-confirmed moves**.

---

### Alpha 003 — Open-Volume Correlation

**Formula:**
```
(-1 * correlation(rank(open), rank(volume), 10))
```

**Implementation:**
```python
def alpha003(o, v):
    return (-ts_corr(rank(o), rank(v), 10)
            .stack('ticker')
            .swaplevel()
            .replace([-np.inf, np.inf], np.nan))
```

**Interpretation**: When stocks that open high also have high volume (positive correlation), the alpha is negative. This is another **contrarian** signal — high-volume opening gaps tend to reverse.

---

### Alpha 007 — Conditional Momentum-Reversal

**Formula:**
```
(adv20 < volume)
    ? ((-ts_rank(abs(ts_delta(close, 7)), 60)) * sign(ts_delta(close, 7)))
    : -1
```

**Implementation:**
```python
def alpha007(c, v, adv20):
    delta7 = ts_delta(c, 7)
    return (-ts_rank(abs(delta7), 60)
            .mul(sign(delta7))
            .where(adv20 < v, -1)
            .stack('ticker')
            .swaplevel())
```

**Interpretation**:
- **If volume > 20-day average** (unusual activity): the signal is the 60-day rank of 7-day absolute price change, multiplied by its direction, then negated → **momentum reversal on high volume**
- **If volume ≤ 20-day average** (normal activity): the signal is simply -1 (flat bearish)

**Trading intuition**: Unusual volume with large price moves tends to revert; normal-volume days are mildly bearish.

---

### Alpha 012 — Volume-Price Divergence (Simple)

**Formula:**
```
sign(ts_delta(volume, 1)) * -ts_delta(close, 1)
```

**Interpretation**:
- If volume increased and price went up → bearish (-1 × positive = negative)
- If volume increased and price went down → bullish (-1 × negative = positive)
- If volume decreased and price went up → bullish (+1 × ... wait, actually: sign is -1 for decreased volume, × -delta_close)

This captures the idea that **price moves on increasing volume are overextended** and will revert.

---

### Alpha 021 — Regime-Based Signal

**Formula:**
```
ts_mean(close, 8) + ts_std(close, 8) < ts_mean(close, 2)
    ? -1
    : (ts_mean(close, 2) < ts_mean(close, 8) - ts_std(close, 8)
        ? 1
        : (volume / adv20 < 1 ? -1 : 1))
```

**Interpretation**: This is a three-regime model:
1. **Breakout above upper Bollinger-like band** (short-term mean > 8-day mean + 1 std): **Bearish (-1)** — overbought
2. **Breakdown below lower band** (short-term mean < 8-day mean - 1 std): **Bullish (+1)** — oversold
3. **Normal range**: Check if volume is below average → bearish; above average → bullish

---

### Alpha 041 — Geometric Mean vs VWAP

**Formula:**
```
power(high * low, 0.5) - vwap
```

**Implementation:**
```python
def alpha041(h, l, vwap):
    return (power(h.mul(l), 0.5).sub(vwap)
            .stack('ticker').swaplevel())
```

**Interpretation**: The geometric mean of high and low minus the VWAP. When the geometric mean exceeds VWAP, the stock traded at relatively high levels during the day (bullish).

---

### Alpha 101 — Intraday Return Relative to Range

**Formula:**
```
((close - open) / ((high - low) + .001))
```

**Implementation:**
```python
def alpha101(o, h, l, c):
    return (c.sub(o).div(h.sub(l).add(1e-3))
            .stack('ticker').swaplevel())
```

**Interpretation**: The close-to-open return normalized by the day's range. Values near +1 mean the stock closed near the high (bullish), values near -1 mean it closed near the low (bearish). The `+ .001` prevents division by zero.

---

## 8. Evaluating Alpha Quality

After computing each alpha, the notebook evaluates its predictive power using several methods.

### 8.1 Mutual Information Score

```python
def get_mutual_info_score(returns, alpha, n=100000):
    df = pd.DataFrame({'y': returns, 'alpha': alpha}).dropna().sample(n=n)
    return mutual_info_regression(y=df.y, X=df[['alpha']])[0]
```

**Mutual information** measures the general dependence between the alpha signal and forward returns. Unlike correlation, it captures **nonlinear** relationships. Higher values indicate more predictive power.

Usage after each alpha:
```python
mi[alpha] = get_mutual_info_score(alphas.ret_fwd, alphas[f'{alpha:03}'])
```

### 8.2 Distribution Plots

```python
sns.distplot(alphas[f'{alpha:03}'])
```

Visualizes the distribution of alpha values. Good alphas should have a **smooth, roughly symmetric distribution** without excessive concentration at specific values. Heavy tails or multimodality may indicate interesting signal structure.

### 8.3 Joint Plots with Forward Returns

```python
g = sns.jointplot(x=f'{alpha:03}', y='ret_fwd', data=alphas)
```

Shows the bivariate relationship between the alpha signal and next-day returns. Look for:
- **Monotonic relationship**: Higher alpha values → consistently higher/lower returns
- **Spread**: How much of the return variation the alpha explains
- **Outliers**: Whether extreme alpha values predict extreme returns

### 8.4 Further Evaluation (in separate notebooks)

The evaluation continues in `04_factor_evaluation.ipynb` and `05_alphalens_analysis.ipynb`:

- **Spearman rank correlation** (Information Coefficient) between alpha and forward returns
- **Feature importance** from gradient boosting models trained on all alphas
- **SHAP values** for interpreting which alphas contribute most
- **Alphalens tearsheets**: quantile returns, turnover analysis, cumulative factor returns

---

## 9. End-to-End Workflow

Here is the complete workflow to compute and evaluate the 101 alphas:

### Step 1: Prepare Data

Run `01_sample_selection.ipynb` to:
- Load raw OHLCV data from `data/assets.h5`
- Select the 500 most-traded stocks
- Remove outliers
- Compute historical returns at multiple horizons
- Compute 1-day forward returns (the target)
- Save to `data.h5`

### Step 2: Compute Alphas

Run `03_101_formulaic_alphas.ipynb` to:
1. Load the prepared data
2. Unstack into wide-format matrices (dates × tickers)
3. Compute derived variables (vwap, adv20)
4. For each of the 101 alphas:
   - Compute the alpha signal
   - Store in the `alphas` DataFrame
   - Persist to `alphas.h5`
   - Visualize the distribution
   - Compute mutual information with forward returns

### Step 3: Evaluate Factors

Run `04_factor_evaluation.ipynb` to:
- Compute bivariate metrics (rank IC, mutual information) for all alphas
- Train a gradient boosting model using all alphas as features
- Analyze feature importance and SHAP values

Run `05_alphalens_analysis.ipynb` to:
- Generate Alphalens tearsheets
- Analyze quantile returns
- Measure factor turnover
- Assess portfolio performance by factor quintiles

### Typical Alpha Computation Pattern

Every alpha follows the same pattern in the notebook:

```python
# 1. Define the alpha function
def alpha042(vwap, c):
    """rank(vwap - close) / rank(vwap + close)"""
    return (rank(vwap.sub(c)).div(rank(vwap.add(c)))
            .stack('ticker').swaplevel())

# 2. Set the alpha number
alpha = 42

# 3. Compute and store
alphas[f'{alpha:03}'] = alpha042(vwap, c)

# 4. Persist
alphas[f'{alpha:03}'].to_hdf('alphas.h5', f'alphas/{alpha:03}')

# 5. Visualize distribution
sns.distplot(alphas[f'{alpha:03}'])

# 6. Joint plot with forward returns
g = sns.jointplot(x=f'{alpha:03}', y='ret_fwd', data=alphas)

# 7. Compute mutual information
mi[alpha] = get_mutual_info_score(alphas.ret_fwd, alphas[f'{alpha:03}'])
```

### Collecting All Alphas

At the end of the notebook, all computed alphas are consolidated:

```python
alphas = []
with pd.HDFStore('alphas.h5') as store:
    keys = [k[1:] for k in store.keys()]
    for key in keys:
        i = int(key.split('/')[-1])
        alphas.append(store[key].to_frame(i))
alphas = pd.concat(alphas, axis=1)
alphas.to_hdf('data.h5', 'factors/formulaic')
```

---

## 10. Key Takeaways and Next Steps

### Recurring Themes in the 101 Alphas

1. **Contrarian / Mean-Reversion Dominance**: Most alphas are **negated** (`-1 *`), betting on reversal of recent patterns. This is consistent with the short holding periods (0.6–6.4 days).

2. **Rank Everything**: Nearly every alpha uses `rank()` to convert raw values into cross-sectional percentile ranks. This provides:
   - Robustness to outliers
   - Stationarity over time
   - Comparability across different stocks

3. **Volume-Price Relationships**: Many alphas examine how volume and price interact — divergence between volume changes and price changes is a strong recurring signal.

4. **Conditional Logic**: Several alphas use ternary conditions to switch between different signal regimes (e.g., high-volume vs. low-volume days).

5. **Nesting and Composition**: Complex alphas nest multiple operations — e.g., `rank(ts_corr(rank(x), rank(y), window))` computes a ranked correlation of ranked values, creating a doubly-robust signal.

### Caveats

- **Multiple testing bias**: With 101 alphas, many will appear significant by chance. The paper itself acknowledges this — these alphas are meant to be used in combination, not individually.
- **Transaction costs**: Short holding periods mean high turnover. Real-world alpha must exceed trading costs.
- **Data snooping**: These specific formulas were optimized on historical data. Out-of-sample performance may differ.
- **Market cap of VWAP**: The notebook approximates VWAP as the average of OHLC, which is a rough approximation.

### Suggested Next Steps

1. **Run the notebooks end-to-end** starting with `01_sample_selection.ipynb`, then `03_101_formulaic_alphas.ipynb`
2. **Study the evaluation notebooks** (`04_factor_evaluation.ipynb`, `05_alphalens_analysis.ipynb`) to understand which alphas have the strongest signals
3. **Explore Chapter 4** (`04_alpha_factor_research/`) for additional context on alpha factor research methodology
4. **Read Chapter 8** (`08_ml4t_workflow/`) for end-to-end ML strategy backtesting using these factors as features
5. **Combine alphas**: Use the factors as input features for ML models (Chapters 7, 11, 12) to predict returns
6. **Experiment**: Modify the alpha formulas, change window sizes, or create your own novel alphas

### Reference

- **Paper**: [101 Formulaic Alphas](https://arxiv.org/pdf/1601.00991.pdf), Kakushadze (2016)
- **Book**: [Finding Alphas](https://www.wiley.com/en-us/Finding+Alphas%3A+A+Quantitative+Approach+to+Building+Trading+Strategies%2C+2nd+Edition-p-9781119571278), Tulchinsky (2019)
- **Repository**: [machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading) by Stefan Jansen
