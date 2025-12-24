import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime
import cvxpy as cp

tickers = [
    "AAPL","MSFT","GOOGL","AMZN","TSLA","BRK-B","NVDA","META",
    "UNH","JNJ","V","WMT","JPM","PG","MA","HD","DIS","PYPL",
    "BAC","CMCSA"
]

start_date = "2020-01-01"
end_date   = datetime.today().strftime("%Y-%m-%d")

# helper: robustly extract Adj Close / Close / numeric price column from yf.download DF
def extract_price_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        tops = list(df.columns.get_level_values(0))
        if "Adj Close" in tops:
            return df.xs("Adj Close", axis=1, level=0).copy()
        if "Close" in tops:
            return df.xs("Close", axis=1, level=0).copy()
        # fallback: numeric columns
        return df.select_dtypes(include=[np.number]).copy()
    else:
        if "Adj Close" in df.columns:
            col = df["Adj Close"]
            return col.to_frame() if getattr(col, "ndim", 1) == 1 else col.copy()
        if "Close" in df.columns:
            col = df["Close"]
            return col.to_frame() if getattr(col, "ndim", 1) == 1 else col.copy()
        return df.select_dtypes(include=[np.number]).copy()

# download main universe (explicit auto_adjust to avoid API default changes)
raw = yf.download(tickers, start=start_date, end=end_date, auto_adjust=False, progress=False)

prices = extract_price_table(raw)
prices = prices.dropna(axis=1, how="all")
rets = prices.pct_change().dropna(how="all")
assets = prices.columns.tolist()

def max_drawdown(series):
    roll_max = series.cummax()
    dd = (series - roll_max) / roll_max
    return dd.min()

def sharpe_ratio(returns, rf=0.0):
    return np.sqrt(252) * (returns.mean() - rf) / returns.std()

def sortino_ratio(returns, rf=0.0):
    downside = returns[returns < 0].std()
    return np.sqrt(252) * (returns.mean() - rf) / downside

def beta(returns, benchmark):
    common = returns.index.intersection(benchmark.index)
    r = returns.loc[common]
    b = benchmark.loc[common]
    cov = np.cov(r, b)[0][1]
    var = b.var()
    return cov / var if var != 0 else np.nan

def volatility_targeting(portfolio_returns, target_vol=0.10):
    realized = portfolio_returns.std() * np.sqrt(252)
    scale = target_vol / realized
    return portfolio_returns * scale

equal_weights = np.repeat(1/len(assets), len(assets))
equal_nav = (1 + rets.dot(equal_weights)).cumprod()

def market_cap_weighted_nav(tickers, prices):
    caps = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).info or {}
            caps[t] = info.get("marketCap")
        except Exception:
            caps[t] = np.nan
    caps = pd.Series(caps).dropna()
    valid = [t for t in prices.columns if t in caps.index]
    caps = caps.loc[valid]
    if caps.sum() <= 0:
        weights = pd.Series(1.0 / len(valid), index=valid)
    else:
        weights = caps / caps.sum()
    r = prices[valid].pct_change().dropna()
    nav = (1 + r.dot(weights)).cumprod()
    return nav, weights

nav_mktcap, w_mkt = market_cap_weighted_nav(assets, prices)

def compute_rebalanced_portfolio_returns(price_df, rebalance_period=20, method="equal"):
    returns = price_df.pct_change().dropna()
    vol_df = returns.rolling(window=rebalance_period, min_periods=rebalance_period).std().shift(1)
    valid = vol_df.dropna(how='any').index
    if len(valid) == 0:
        # relax requirement if not enough history
        vol_df = returns.rolling(window=rebalance_period, min_periods=max(1, rebalance_period//2)).std().shift(1)
        valid = vol_df.dropna(how='any').index
    if len(valid) == 0:
        raise RuntimeError("Insufficient history to compute rolling vol for rebalancing.")
    start = valid[0]
    returns = returns.loc[start:]
    vol_df = vol_df.loc[start:]

    nav = pd.Series(index=returns.index, dtype=float)
    nav.iloc[0] = 1.0
    current = 1.0
    dates = list(returns.index)
    n_assets = returns.shape[1]

    for i in range(0, len(dates), rebalance_period):
        window = dates[i:i+rebalance_period]
        if len(window) < 2:
            continue
        vol = vol_df.loc[window[0]]
        if method == "equal":
            w = np.repeat(1/n_assets, n_assets)
        elif method == "risk_parity":
            inv = 1 / vol.replace(0, np.nan)
            inv = inv.fillna(0)
            if inv.sum() == 0:
                w = np.repeat(1/n_assets, n_assets)
            else:
                w = inv / inv.sum()
        else:
            raise ValueError("Unknown method")
        wrets = returns.loc[window].dot(w)
        for j in range(1, len(window)):
            current *= (1 + wrets.iloc[j])
            nav.loc[window[j]] = current
    return nav

nav_equal_reb = compute_rebalanced_portfolio_returns(prices, 20, "equal")
nav_rp = compute_rebalanced_portfolio_returns(prices, 20, "risk_parity")

def risk_parity_max_div(prices):
    r = prices.pct_change().dropna()
    vol = r.std()
    corr = r.corr()
    avg_corr = corr.mean().mean() if isinstance(corr, pd.DataFrame) else corr.mean()
    # avoid shape mismatch; compute per-asset max-div proxy
    max_div = 1.0 / (avg_corr + 1e-12)
    rp = (1.0 / vol)
    rp = rp / rp.sum()
    hybrid = 0.5 * rp + 0.5 * (rp / rp.sum())
    return hybrid

hybrid_weights = risk_parity_max_div(prices)
nav_hybrid = (1 + rets.dot(hybrid_weights)).cumprod()

# helper: download and extract a single series (robust)
def get_price_series(symbol, start, end):
    df = yf.download(symbol, start=start, end=end, auto_adjust=False, progress=False)
    tbl = extract_price_table(df)
    if tbl.empty:
        return pd.Series(dtype=float)
    # if table has multiple columns (unlikely for single ticker), take first column / align index
    if isinstance(tbl, pd.DataFrame) and tbl.shape[1] > 1:
        return tbl.iloc[:, 0]
    return tbl.iloc[:, 0] if isinstance(tbl, pd.DataFrame) else tbl

def etf_replication(prices, target="SPY"):
    spy = get_price_series(target, start=prices.index[0].strftime("%Y-%m-%d"),
                           end=prices.index[-1].strftime("%Y-%m-%d"))
    if spy.empty:
        raise RuntimeError(f"Unable to download price series for target {target}")
    spy_ret = spy.pct_change().dropna()
    rets = prices.pct_change().dropna().loc[spy_ret.index].dropna(axis=1, how="all")
    if rets.shape[1] == 0:
        raise RuntimeError("No overlapping assets with target series for replication.")
    n = rets.shape[1]

    w = cp.Variable(n)
    objective = cp.Minimize(cp.sum_squares(spy_ret.values - rets.values @ w))
    constraints = [w >= 0, cp.sum(w) == 1]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.OSQP, warm_start=True)
    if w.value is None:
        weights = pd.Series(1.0 / n, index=rets.columns)
    else:
        weights = pd.Series(np.maximum(w.value, 0.0), index=rets.columns)
        weights = weights / weights.sum()
    return weights

w_rep = etf_replication(prices)
nav_rep = (1 + rets.dot(w_rep.reindex(rets.columns).fillna(0))).cumprod()

nav_blended = 0.5 * nav_mktcap.reindex(nav_rp.index).fillna(method="ffill") \
              + 0.5 * nav_rp
rp_returns = nav_rp.pct_change().dropna()
mkt_returns = nav_mktcap.pct_change().dropna()

print("\n-PERFORMANCE STATISTICS-")
print("Sharpe (Risk-Parity):", sharpe_ratio(rp_returns))
print("Sortino:", sortino_ratio(rp_returns))
print("Beta vs Market-Cap:", beta(rp_returns, mkt_returns))
print("Max Drawdown (Risk-Parity):", max_drawdown(nav_rp))

plt.figure(figsize=(14,8))
plt.plot(equal_nav, label="Equal-Weight")
plt.plot(nav_mktcap, label="Market-Cap")
plt.plot(nav_rp, label="Risk Parity")
plt.plot(nav_hybrid, label="Hybrid: RP + MaxDiv")
plt.plot(nav_blended, label="Blended Passive + Smart-Beta")
plt.plot(nav_rep, label="ETF Replicator")
plt.title("Passive Portfolio Strategies")
plt.grid(True)
plt.legend()
plt.show()