import itertools
import os
import numpy as np
import pandas as pd
import yfinance as yf

GOLD_CANDIDATES = ["GC=F", "XAUUSD=X"]
START_IDX = int(os.environ.get("START_IDX", "0"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "50000"))
MIN_SIGNALS_PER_DAY = float(os.environ.get("MIN_SIGNALS_PER_DAY", "4.5"))
COST_PER_TRADE = float(os.environ.get("COST_PER_TRADE", "0.50"))
STRESS_COST_PER_TRADE = float(os.environ.get("STRESS_COST_PER_TRADE", "1.25"))
OUT_CSV = "gold_m15_top_strategies.csv"
BARS_PER_DAY = 95.0


def fetch_gold_m15() -> tuple[str, pd.DataFrame]:
    for sym in GOLD_CANDIDATES:
        raw = yf.download(sym, period="60d", interval="15m", auto_adjust=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw[["Open", "High", "Low", "Close"]].dropna().copy()
        if len(df) >= 500:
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
    max_hold: int = 10,
) -> dict | None:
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

        end_j = min(i + max_hold, n - 1)
        exit_price = close[end_j]
        exit_idx = end_j

        for j in range(i + 1, end_j + 1):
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
        return None

    arr = np.asarray(pnls, dtype=float)
    total_pnl = float(arr.sum())
    equity = np.cumsum(arr)
    peaks = np.maximum.accumulate(equity)
    max_dd = float((peaks - equity).max()) if len(equity) > 0 else 0.0
    expectancy = float(arr.mean())
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    win_rate = float((len(wins) / trades) * 100.0)
    gross_win = float(wins.sum()) if len(wins) > 0 else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) > 0 else 0.0
    profit_factor = float(gross_win / gross_loss) if gross_loss > 0 else 99.0

    return {
        "trades": trades,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "net_pnl": total_pnl,
        "expectancy": expectancy,
        "max_dd": max_dd,
    }


def build_high_freq_grid(target_size: int = 50000) -> list[tuple]:
    grid = []

    for fast_p, slow_p, atr_p, sl_m, tp_m, max_h in itertools.product(
        [3, 4, 5, 6, 7, 8, 9, 10, 12, 14],
        [12, 15, 18, 21, 24, 28, 32, 36, 40, 45, 50, 55],
        [5, 7, 10, 14],
        [0.6, 0.8, 1.0, 1.2, 1.5],
        [0.8, 1.0, 1.2, 1.5, 1.8, 2.2],
        [6, 10, 14],
    ):
        if fast_p < slow_p:
            grid.append(("FAST_EMA_CROSS", fast_p, slow_p, atr_p, 0, sl_m, tp_m, max_h))
            if len(grid) >= target_size:
                return grid[:target_size]

    for bb_p, bb_m, rsi_p, th, sl_m, tp_m, max_h in itertools.product(
        [8, 10, 12, 14, 16, 20],
        [1.2, 1.4, 1.6, 1.8, 2.0],
        [5, 7, 9, 14],
        [25, 30, 35, 40],
        [0.6, 0.8, 1.0, 1.2, 1.5],
        [0.8, 1.0, 1.2, 1.5, 1.8, 2.2],
        [6, 10, 14],
    ):
        grid.append(("SCALP_RSI_BB", bb_p, bb_m, rsi_p, th, sl_m, tp_m, max_h))
        if len(grid) >= target_size:
            return grid[:target_size]

    for ema_p, rsi_p, th, sl_m, tp_m, max_h in itertools.product(
        [15, 21, 30, 40, 50],
        [5, 7, 9, 14],
        [30, 35, 40, 45],
        [0.6, 0.8, 1.0, 1.2, 1.5],
        [0.8, 1.2, 1.5, 1.8, 2.2],
        [6, 10, 14],
    ):
        grid.append(("FAST_TREND_RSI", ema_p, 0.0, rsi_p, th, sl_m, tp_m, max_h))
        if len(grid) >= target_size:
            return grid[:target_size]

    for dc_p, ema_p, atr_p, sl_m, tp_m, max_h in itertools.product(
        [4, 6, 8, 10, 12, 15],
        [0, 21, 34, 50],
        [5, 7, 10, 14],
        [0.6, 0.8, 1.0, 1.2, 1.5],
        [0.8, 1.2, 1.5, 1.8, 2.2],
        [6, 10, 14],
    ):
        grid.append(("FAST_DC_BREAK", dc_p, ema_p, atr_p, 0, sl_m, tp_m, max_h))
        if len(grid) >= target_size:
            return grid[:target_size]

    return grid[:target_size]


def main() -> None:
    sym, df = fetch_gold_m15()
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)

    trading_days = max(1.0, len(df) / BARS_PER_DAY)
    min_total_trades = max(20, int(trading_days * MIN_SIGNALS_PER_DAY))
    split_idx = int(len(df) * 0.70)
    min_oos_trades = max(10, int((len(df) - split_idx) / BARS_PER_DAY * (MIN_SIGNALS_PER_DAY * 0.75)))

    atr_cache = {p: compute_atr(high, low, close, p) for p in [5, 7, 10, 14]}
    rsi_cache = {p: compute_rsi(close, p) for p in [5, 7, 9, 14]}
    bb_cache = {
        (p, m): compute_bb(close, p, m)
        for p, m in itertools.product([8, 10, 12, 14, 16, 20], [1.2, 1.4, 1.6, 1.8, 2.0])
    }
    ema_periods = set([3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 18, 21, 24, 28, 30, 32, 34, 36, 40, 45, 50, 55])
    ema_cache = {p: compute_ema(close, p) for p in ema_periods}
    dc_cache = {p: compute_donchian(high, low, p) for p in [4, 6, 8, 10, 12, 15]}

    full_grid = build_high_freq_grid(50000)
    end_idx = min(len(full_grid), START_IDX + BATCH_SIZE)
    sub_grid = full_grid[START_IDX:end_idx]

    print(
        f"Symbol: {sym} | Bars: {len(df)} (~{trading_days:.1f} days) | "
        f"Min Signals/Day: {MIN_SIGNALS_PER_DAY} (Min Trades: {min_total_trades}) | "
        f"Testing [{START_IDX}..{end_idx}] of {len(full_grid)}"
    )

    results = []
    for idx, item in enumerate(sub_grid, start=START_IDX):
        fam, p1, p2, p3, th, sl_m, tp_m, max_h = item
        atr = atr_cache[14] if fam in {"SCALP_RSI_BB", "FAST_TREND_RSI"} else atr_cache[int(p3)]

        if fam == "FAST_EMA_CROSS":
            fast_e = ema_cache[int(p1)]
            slow_e = ema_cache[int(p2)]
            prev_diff = np.roll(fast_e - slow_e, 1)
            prev_diff[0] = 0.0
            curr_diff = fast_e - slow_e
            long_sig = (prev_diff <= 0) & (curr_diff > 0)
            short_sig = (prev_diff >= 0) & (curr_diff < 0)
        elif fam == "SCALP_RSI_BB":
            bb_l, bb_u = bb_cache[(int(p1), float(p2))]
            rsi = rsi_cache[int(p3)]
            long_sig = (close <= bb_l) & (rsi <= th)
            short_sig = (close >= bb_u) & (rsi >= (100 - th))
        elif fam == "FAST_TREND_RSI":
            ema = ema_cache[int(p1)]
            rsi = rsi_cache[int(p3)]
            long_sig = (close > ema) & (rsi <= th)
            short_sig = (close < ema) & (rsi >= (100 - th))
        elif fam == "FAST_DC_BREAK":
            dc_l, dc_u = dc_cache[int(p1)]
            long_sig = close > dc_u
            short_sig = close < dc_l
            if int(p2) > 0:
                ema_flt = ema_cache[int(p2)]
                long_sig = long_sig & (close > ema_flt)
                short_sig = short_sig & (close < ema_flt)
        else:
            continue

        full_res = simulate_signals(
            long_sig, short_sig, close, high, low, atr, sl_m, tp_m, COST_PER_TRADE, min_total_trades, int(max_h)
        )
        if full_res is None or full_res["net_pnl"] <= 0:
            continue

        oos_res = simulate_signals(
            long_sig[split_idx:], short_sig[split_idx:], close[split_idx:], high[split_idx:], low[split_idx:],
            atr[split_idx:], sl_m, tp_m, COST_PER_TRADE, min_oos_trades, int(max_h)
        )
        if oos_res is None or oos_res["profit_factor"] < 1.15 or oos_res["net_pnl"] <= 0:
            continue

        stress_full = simulate_signals(
            long_sig, short_sig, close, high, low, atr, sl_m, tp_m, STRESS_COST_PER_TRADE, min_total_trades, int(max_h)
        )
        stress_oos = simulate_signals(
            long_sig[split_idx:], short_sig[split_idx:], close[split_idx:], high[split_idx:], low[split_idx:],
            atr[split_idx:], sl_m, tp_m, STRESS_COST_PER_TRADE, min_oos_trades, int(max_h)
        )
        stress_full_pnl = stress_full["net_pnl"] if stress_full else -999999.0
        stress_oos_pnl = stress_oos["net_pnl"] if stress_oos else -999999.0

        sig_per_day = full_res["trades"] / trading_days
        dd_safe = max(full_res["max_dd"], 1.0)
        ret_dd_ratio = full_res["net_pnl"] / dd_safe

        results.append({
            "rank_idx": idx,
            "family": fam,
            "p1": p1,
            "p2": p2,
            "p3": p3,
            "th": th,
            "sl_atr": sl_m,
            "tp_atr": tp_m,
            "max_hold": max_h,
            "signals_per_day": round(sig_per_day, 1),
            "full_trades": full_res["trades"],
            "win_rate_pct": round(full_res["win_rate"], 1),
            "full_pnl": round(full_res["net_pnl"], 2),
            "full_dd": round(full_res["max_dd"], 2),
            "ret_dd": round(ret_dd_ratio, 2),
            "oos_pf": round(oos_res["profit_factor"], 2),
            "oos_pnl": round(oos_res["net_pnl"], 2),
            "stress_full_pnl": round(stress_full_pnl, 2),
            "stress_oos_pnl": round(stress_oos_pnl, 2),
        })

    if not results:
        print("No high-frequency strategy passed the validation filter.")
        return

    out_df = pd.DataFrame(results).sort_values(
        by=["stress_oos_pnl", "ret_dd", "oos_pnl"], ascending=False
    )
    out_df.head(50).to_csv(OUT_CSV, index=False)
    print(f"\nFound {len(out_df)} validated high-frequency strategies. Top 15:")
    print(out_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
