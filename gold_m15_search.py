import itertools
import os
import numpy as np
import pandas as pd
import yfinance as yf

GOLD_CANDIDATES = ["GC=F", "XAUUSD=X"]
START_IDX = int(os.environ.get("START_IDX", "0"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "50000"))
MIN_TRADES = int(os.environ.get("MIN_TRADES", "15"))
COST_PER_TRADE = float(os.environ.get("COST_PER_TRADE", "0.50"))
VALIDATION_MODE = os.environ.get("VALIDATION_MODE", "true").strip().lower() == "true"
OUT_CSV = "gold_m15_top_strategies.csv"

CANDIDATE_INDICES = [
    47505, 39405, 44880, 42105, 39404, 36495, 30770, 47430, 36630, 42104,
    9029, 11654, 8954, 17203, 2621, 2591, 2479, 2587,
]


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


def compute_donchian(high: np.ndarray, low: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    h = pd.Series(high, dtype=float).shift(1)
    l = pd.Series(low, dtype=float).shift(1)
    upper = h.rolling(period).max()
    lower = l.rolling(period).min()
    return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)


def simulate_signals(
    long_sig: np.ndarray,
    short_sig: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    sl_mult: float,
    tp_mult: float,
    cost_per_trade: float,
    min_trades: int,
    max_hold: int = 24,
) -> dict:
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
        net_pnl = raw_pnl - cost_per_trade
        pnls.append(net_pnl)
        i = exit_idx + 1

    trades = len(pnls)
    if trades < min_trades:
        return {
            "trades": trades,
            "win_rate": 0.0,
            "payoff": 0.0,
            "profit_factor": 0.0,
            "net_pnl": 0.0,
            "expectancy": 0.0,
            "max_dd": 0.0,
        }

    arr = np.asarray(pnls, dtype=float)
    equity = np.cumsum(arr)
    peaks = np.maximum.accumulate(equity)
    max_dd = float((peaks - equity).max()) if len(equity) > 0 else 0.0
    total_pnl = float(arr.sum())
    expectancy = float(arr.mean())
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    win_rate = float((len(wins) / trades) * 100.0)
    gross_win = float(wins.sum()) if len(wins) > 0 else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) > 0 else 0.0
    profit_factor = float(gross_win / gross_loss) if gross_loss > 0 else 99.0
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 0.0
    payoff = float(avg_win / avg_loss) if avg_loss > 0 else 0.0
    return {
        "trades": trades,
        "win_rate": win_rate,
        "payoff": payoff,
        "profit_factor": profit_factor,
        "net_pnl": total_pnl,
        "expectancy": expectancy,
        "max_dd": max_dd,
    }


def build_grid(target_size: int = 50000) -> list[tuple]:
    grid = []

    for bb_p, bb_m, rsi_p, th, sl_m, tp_m in itertools.product(
        [14, 20, 26], [1.5, 2.0, 2.5], [7, 14, 21], [20, 25, 30, 35], [0.8, 1.2, 1.6, 2.0], [1.2, 1.8, 2.4, 3.0]
    ):
        grid.append(("MR_BB_RSI", bb_p, bb_m, rsi_p, th, sl_m, tp_m))
        if len(grid) >= target_size:
            return grid[:target_size]

    for ema_p, rsi_p, th, sl_m, tp_m in itertools.product(
        [34, 50, 89, 100, 144, 200], [7, 14, 21], [20, 25, 30, 35, 40, 45], [0.8, 1.2, 1.6, 2.0], [1.2, 1.8, 2.4, 3.0]
    ):
        grid.append(("TREND_EMA_RSI", ema_p, 0.0, rsi_p, th, sl_m, tp_m))
        if len(grid) >= target_size:
            return grid[:target_size]

    for fast_p, slow_p, atr_p, sl_m, tp_m in itertools.product(
        range(5, 45, 2), range(30, 180, 4), [7, 14, 21], [0.8, 1.2, 1.6, 2.0, 2.4], [1.2, 1.8, 2.4, 3.0, 3.6]
    ):
        if fast_p < slow_p:
            grid.append(("EMA_CROSS", fast_p, slow_p, atr_p, 0, sl_m, tp_m))
            if len(grid) >= target_size:
                return grid[:target_size]

    for dc_p, ema_p, atr_p, sl_m, tp_m in itertools.product(
        [10, 15, 20, 30, 40, 55], [0, 50, 100, 200], [7, 14, 21], [0.8, 1.2, 1.6, 2.0], [1.5, 2.0, 2.5, 3.0, 3.5]
    ):
        grid.append(("DC_BREAKOUT", dc_p, ema_p, atr_p, 0, sl_m, tp_m))
        if len(grid) >= target_size:
            return grid[:target_size]

    return grid[:target_size]


def build_signals_for_item(item: tuple, close: np.ndarray, high: np.ndarray, low: np.ndarray):
    fam, p1, p2, p3, th, sl_m, tp_m = item
    atr_p = 14 if fam in {"MR_BB_RSI", "TREND_EMA_RSI"} else int(p3)
    atr = compute_atr(high, low, close, atr_p)

    if fam == "MR_BB_RSI":
        bb_l, bb_u = compute_bb(close, int(p1), float(p2))
        rsi = compute_rsi(close, int(p3))
        long_sig = (close <= bb_l) & (rsi <= th)
        short_sig = (close >= bb_u) & (rsi >= (100 - th))
    elif fam == "TREND_EMA_RSI":
        ema = compute_ema(close, int(p1))
        rsi = compute_rsi(close, int(p3))
        long_sig = (close > ema) & (rsi <= th)
        short_sig = (close < ema) & (rsi >= (100 - th))
    elif fam == "EMA_CROSS":
        fast_e = compute_ema(close, int(p1))
        slow_e = compute_ema(close, int(p2))
        prev_diff = np.roll(fast_e - slow_e, 1)
        prev_diff[0] = 0.0
        curr_diff = fast_e - slow_e
        long_sig = (prev_diff <= 0) & (curr_diff > 0)
        short_sig = (prev_diff >= 0) & (curr_diff < 0)
    elif fam == "DC_BREAKOUT":
        dc_l, dc_u = compute_donchian(high, low, int(p1))
        long_sig = close > dc_u
        short_sig = close < dc_l
        if int(p2) > 0:
            ema_flt = compute_ema(close, int(p2))
            long_sig = long_sig & (close > ema_flt)
            short_sig = short_sig & (close < ema_flt)
    else:
        return None, None, None

    return long_sig, short_sig, atr


def run_validation(sym: str, df: pd.DataFrame, full_grid: list[tuple]) -> None:
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    split_idx = int(len(df) * 0.70)

    print(f"Validation Mode | Symbol: {sym} | Total Bars: {len(df)} | Split Bar: {split_idx} (70% IS / 30% OOS)")
    rows = []
    for idx in CANDIDATE_INDICES:
        if idx < 0 or idx >= len(full_grid):
            continue
        item = full_grid[idx]
        fam, p1, p2, p3, th, sl_m, tp_m = item
        long_sig, short_sig, atr = build_signals_for_item(item, close, high, low)
        if long_sig is None:
            continue

        full_res = simulate_signals(
            long_sig, short_sig, close, high, low, atr, sl_m, tp_m, COST_PER_TRADE, MIN_TRADES
        )
        is_res = simulate_signals(
            long_sig[:split_idx], short_sig[:split_idx], close[:split_idx], high[:split_idx], low[:split_idx],
            atr[:split_idx], sl_m, tp_m, COST_PER_TRADE, 5
        )
        oos_res = simulate_signals(
            long_sig[split_idx:], short_sig[split_idx:], close[split_idx:], high[split_idx:], low[split_idx:],
            atr[split_idx:], sl_m, tp_m, COST_PER_TRADE, 3
        )
        stress_res = simulate_signals(
            long_sig, short_sig, close, high, low, atr, sl_m, tp_m, COST_PER_TRADE * 2.0, MIN_TRADES
        )

        rows.append({
            "rank_idx": idx,
            "family": fam,
            "p1": p1,
            "p2": p2,
            "p3": p3,
            "th": th,
            "sl_atr": sl_m,
            "tp_atr": tp_m,
            "full_trades": full_res["trades"],
            "full_pnl": round(full_res["net_pnl"], 2),
            "full_dd": round(full_res["max_dd"], 2),
            "is_trades": is_res["trades"],
            "is_pnl": round(is_res["net_pnl"], 2),
            "oos_trades": oos_res["trades"],
            "oos_win_pct": round(oos_res["win_rate"], 1),
            "oos_pnl": round(oos_res["net_pnl"], 2),
            "stress_pnl": round(stress_res["net_pnl"], 2),
        })

    out_df = pd.DataFrame(rows).sort_values(by=["oos_pnl", "stress_pnl", "full_pnl"], ascending=False)
    out_df.to_csv(OUT_CSV, index=False)
    print("\nValidation Results (sorted by Out-Of-Sample PnL):")
    print(out_df.to_string(index=False))


def main() -> None:
    sym, df = fetch_gold_m15()
    full_grid = build_grid(50000)

    if VALIDATION_MODE:
        run_validation(sym, df, full_grid)
        return

    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)

    atr_cache = {p: compute_atr(high, low, close, p) for p in [7, 14, 21]}
    rsi_cache = {p: compute_rsi(close, p) for p in [7, 14, 21]}
    bb_cache = {
        (p, m): compute_bb(close, p, m)
        for p, m in itertools.product([14, 20, 26], [1.5, 2.0, 2.5])
    }
    ema_periods = set(
        list(range(5, 45, 2)) + list(range(30, 180, 4)) + [34, 50, 89, 100, 144, 200]
    )
    ema_cache = {p: compute_ema(close, p) for p in ema_periods}
    dc_cache = {p: compute_donchian(high, low, p) for p in [10, 15, 20, 30, 40, 55]}

    end_idx = min(len(full_grid), START_IDX + BATCH_SIZE)
    sub_grid = full_grid[START_IDX:end_idx]
    print(f"Symbol: {sym} | Bars: {len(df)} | Testing indices [{START_IDX}..{end_idx}] of {len(full_grid)}")

    results = []
    for idx, item in enumerate(sub_grid, start=START_IDX):
        fam, p1, p2, p3, th, sl_m, tp_m = item
        atr = atr_cache.get(14) if fam in {"MR_BB_RSI", "TREND_EMA_RSI"} else atr_cache[int(p3)]

        if fam == "MR_BB_RSI":
            bb_l, bb_u = bb_cache[(int(p1), float(p2))]
            rsi = rsi_cache[int(p3)]
            long_sig = (close <= bb_l) & (rsi <= th)
            short_sig = (close >= bb_u) & (rsi >= (100 - th))
        elif fam == "TREND_EMA_RSI":
            ema = ema_cache[int(p1)]
            rsi = rsi_cache[int(p3)]
            long_sig = (close > ema) & (rsi <= th)
            short_sig = (close < ema) & (rsi >= (100 - th))
        elif fam == "EMA_CROSS":
            fast_e = ema_cache[int(p1)]
            slow_e = ema_cache[int(p2)]
            prev_diff = np.roll(fast_e - slow_e, 1)
            prev_diff[0] = 0.0
            curr_diff = fast_e - slow_e
            long_sig = (prev_diff <= 0) & (curr_diff > 0)
            short_sig = (prev_diff >= 0) & (curr_diff < 0)
        elif fam == "DC_BREAKOUT":
            dc_l, dc_u = dc_cache[int(p1)]
            long_sig = close > dc_u
            short_sig = close < dc_l
            if int(p2) > 0:
                ema_flt = ema_cache[int(p2)]
                long_sig = long_sig & (close > ema_flt)
                short_sig = short_sig & (close < ema_flt)
        else:
            continue

        res = simulate_signals(long_sig, short_sig, close, high, low, atr, sl_m, tp_m, COST_PER_TRADE, MIN_TRADES)
        if res["trades"] >= MIN_TRADES:
            results.append({
                "rank_idx": idx,
                "family": fam,
                "p1": p1,
                "p2": p2,
                "p3": p3,
                "threshold": th,
                "sl_atr": sl_m,
                "tp_atr": tp_m,
                "trades": res["trades"],
                "win_rate_pct": round(res["win_rate"], 1),
                "payoff": round(res["payoff"], 2),
                "profit_factor": round(res["profit_factor"], 2),
                "net_pnl": round(res["net_pnl"], 2),
                "expectancy_per_trade": round(res["expectancy"], 4),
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
