import itertools
import os
import numpy as np
import pandas as pd
import yfinance as yf

GOLD_CANDIDATES = ["XAUUSD=X", "GC=F"]
START_IDX = int(os.environ.get("START_IDX", "0"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "50000"))
MIN_TRADES = int(os.environ.get("MIN_TRADES", "15"))
# تكلفة تقديرية بالعملة السعرية للذهب لكل صفقة (يمكن تعديلها حسب السبريد والعمولة)
COST_PER_TRADE = float(os.environ.get("COST_PER_TRADE", "0.50"))
OUT_CSV = "gold_m15_top_strategies.csv"


def fetch_gold_m15() -> tuple[str, pd.DataFrame]:
    for sym in GOLD_CANDIDATES:
        raw = yf.download(sym, period="60d", interval="15m", auto_adjust=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw[["Open", "High", "Low", "Close"]].dropna().copy()
        if len(df) >= 250:
            return sym, df
    raise RuntimeError("Could not fetch sufficient M15 data for Gold from yfinance.")


def compute_rsi(close: np.ndarray, period: int) -> np.ndarray:
    s = pd.Series(close, dtype=float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = np.where(avg_loss == 0.0, 100.0, 100.0 - (100.0 / (1.0 + rs)))
    return np.asarray(rsi, dtype=float)


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    h = pd.Series(high, dtype=float)
    l = pd.Series(low, dtype=float)
    c = pd.Series(close, dtype=float)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return np.asarray(atr, dtype=float)


def compute_ema(close: np.ndarray, period: int) -> np.ndarray:
    return np.asarray(pd.Series(close, dtype=float).ewm(span=period, adjust=False).mean(), dtype=float)


def compute_bb(close: np.ndarray, period: int, mult: float) -> tuple[np.ndarray, np.ndarray]:
    s = pd.Series(close, dtype=float)
    mid = s.rolling(period).mean()
    std = s.rolling(period).std(ddof=0)
    return np.asarray(mid - mult * std, dtype=float), np.asarray(mid + mult * std, dtype=float)


def simulate_signals(
    long_sig: np.ndarray,
    short_sig: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    sl_mult: float,
    tp_mult: float,
    max_hold: int = 24,
) -> tuple[int, float, float]:
    n = len(close)
    pnls = []
    i = 1
    while i < n - 2:
        direction = 0
        if long_sig[i]:
            direction = 1
        elif short_sig[i]:
            direction = -1

        if direction == 0:
            i += 1
            continue

        a = atr[i]
        entry = close[i]
        if np.isnan(a) or a <= 0 or np.isnan(entry):
            i += 1
            continue

        if direction == 1:
            sl = entry - sl_mult * a
            tp = entry + tp_mult * a
        else:
            sl = entry + sl_mult * a
            tp = entry - tp_mult * a

        exit_price = close[min(i + max_hold, n - 1)]
        exit_idx = min(i + max_hold, n - 1)

        for j in range(i + 1, min(i + max_hold + 1, n)):
            if direction == 1:
                if low[j] <= sl:
                    exit_price = sl
                    exit_idx = j
                    break
                if high[j] >= tp:
                    exit_price = tp
                    exit_idx = j
                    break
            else:
                if high[j] >= sl:
                    exit_price = sl
                    exit_idx = j
                    break
                if low[j] <= tp:
                    exit_price = tp
                    exit_idx = j
                    break

        raw_pnl = (exit_price - entry) * direction
        net_pnl = raw_pnl - COST_PER_TRADE
        pnls.append(net_pnl)
        i = exit_idx + 1

    trades = len(pnls)
    if trades < MIN_TRADES:
        return trades, 0.0, 0.0

    arr = np.asarray(pnls, dtype=float)
    total_pnl = float(arr.sum())
    expectancy = float(arr.mean())
    return trades, total_pnl, expectancy


def build_grid() -> list[tuple]:
    # يولّد 50,000 تركيبة منظمة عبر عائلات متعددة للذهب M15
    grid = []

    # 1) Mean Reversion (BB + RSI)
    for bb_p, bb_m, rsi_p, th, sl_m, tp_m in itertools.product(
        [14, 20, 26], [1.5, 2.0, 2.5], [7, 14, 21], [20, 25, 30, 35], [0.8, 1.2, 1.6, 2.0], [1.2, 1.8, 2.4, 3.0]
    ):
        grid.append(("MR_BB_RSI", bb_p, bb_m, rsi_p, th, sl_m, tp_m))
        if len(grid) >= 50000:
            return grid[:50000]

    # 2) Trend Pullback (EMA Filter + RSI)
    for ema_p, rsi_p, th, sl_m, tp_m in itertools.product(
        [50, 100, 200], [7, 14, 21], [25, 30, 35, 40, 45], [0.8, 1.0, 1.2, 1.5, 2.0], [1.2, 1.5, 2.0, 2.5, 3.0]
    ):
        grid.append(("TREND_EMA_RSI", ema_p, 0.0, rsi_p, th, sl_m, tp_m))
        if len(grid) >= 50000:
            return grid[:50000]

    # 3) EMA Cross + ATR
    for fast_p, slow_p, atr_p, sl_m, tp_m in itertools.product(
        range(5, 35, 2), range(30, 150, 6), [7, 14, 21], [0.8, 1.2, 1.6, 2.0], [1.2, 1.8, 2.4, 3.0]
    ):
        if fast_p < slow_p:
            grid.append(("EMA_CROSS", fast_p, slow_p, atr_p, 0, sl_m, tp_m))
            if len(grid) >= 50000:
                return grid[:50000]

    return grid[:50000]


def main() -> None:
    sym, df = fetch_gold_m15()
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)

    atr_cache = {p: compute_atr(high, low, close, p) for p in [7, 14, 21]}
    rsi_cache = {p: compute_rsi(close, p) for p in [7, 14, 21]}
    bb_cache = {
        (p, m): compute_bb(close, p, m)
        for p, m in itertools.product([14, 20, 26], [1.5, 2.0, 2.5])
    }
    ema_cache = {p: compute_ema(close, p) for p in set(list(range(5, 35, 2)) + list(range(30, 150, 6)) + [50, 100, 200])}

    full_grid = build_grid()
    end_idx = min(len(full_grid), START_IDX + BATCH_SIZE)
    sub_grid = full_grid[START_IDX:end_idx]

    print(f"Symbol: {sym} | Bars: {len(df)} | Testing indices [{START_IDX}..{end_idx}] of {len(full_grid)}")

    results = []
    for idx, item in enumerate(sub_grid, start=START_IDX):
        fam, p1, p2, p3, th, sl_m, tp_m = item
        atr = atr_cache.get(14) if fam != "EMA_CROSS" else atr_cache[p3]

        if fam == "MR_BB_RSI":
            bb_l, bb_u = bb_cache[(p1, p2)]
            rsi = rsi_cache[p3]
            long_sig = (close <= bb_l) & (rsi <= th)
            short_sig = (close >= bb_u) & (rsi >= (100 - th))
        elif fam == "TREND_EMA_RSI":
            ema = ema_cache[p1]
            rsi = rsi_cache[p3]
            long_sig = (close > ema) & (rsi <= th)
            short_sig = (close < ema) & (rsi >= (100 - th))
        elif fam == "EMA_CROSS":
            fast_e = ema_cache[p1]
            slow_e = ema_cache[p2]
            prev_diff = np.roll(fast_e - slow_e, 1)
            prev_diff[0] = 0.0
            curr_diff = fast_e - slow_e
            long_sig = (prev_diff <= 0) & (curr_diff > 0)
            short_sig = (prev_diff >= 0) & (curr_diff < 0)
        else:
            continue

        trades, total_pnl, expectancy = simulate_signals(long_sig, short_sig, close, high, low, atr, sl_m, tp_m)
        if trades >= MIN_TRADES:
            results.append({
                "rank_idx": idx,
                "family": fam,
                "p1": p1,
                "p2": p2,
                "p3": p3,
                "threshold": th,
                "sl_atr": sl_m,
                "tp_atr": tp_m,
                "trades": trades,
                "net_pnl": round(total_pnl, 2),
                "expectancy_per_trade": round(expectancy, 4),
            })

    if not results:
        print("No strategy met MIN_TRADES in this batch.")
        return

    out_df = pd.DataFrame(results).sort_values(by=["expectancy_per_trade", "net_pnl"], ascending=False)
    out_df.head(50).to_csv(OUT_CSV, index=False)
    print("\nTop 10 strategies in this batch:")
    print(out_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
