import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

FX_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X",
    "USDCAD=X", "USDCHF=X", "NZDUSD=X", "EURJPY=X",
    "GBPJPY=X", "EURGBP=X", "AUDJPY=X", "EURAUD=X",
]

# تجربة الذهب: نجرّب XAUUSD=X أولاً وإذا لم يرجع بيانات ننتقل لـ GC=F
GOLD_CANDIDATES = ["XAUUSD=X", "GC=F"]

STATE_FILE = "state_fx_meanrev.json"
ACTIVE_TF = os.environ.get("TIMEFRAME", "M15").strip().upper()  # M15 | H4 | D1
EXCLUDE_EURAUD = os.environ.get("EXCLUDE_EURAUD", "false").strip().lower() == "true"
INCLUDE_GOLD = os.environ.get("INCLUDE_GOLD", "true").strip().lower() == "true"

SL_ATR_MULT = 1.2
TP_ATR_MULT = 1.8
BB_PERIOD = 20
BB_STD = 2.0
RSI_PERIOD = 14
ATR_PERIOD = 14


def is_gold_symbol(symbol: str) -> bool:
    return symbol in GOLD_CANDIDATES or "XAU" in symbol or "GC=F" in symbol


def fmt_price(val: float, is_gold: bool) -> str:
    return f"{val:.2f}" if is_gold else f"{val:.5f}"


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)

    sma = close.rolling(BB_PERIOD).mean()
    std = close.rolling(BB_PERIOD).std(ddof=0)
    out["bb_mid"] = sma
    out["bb_u"] = sma + BB_STD * std
    out["bb_l"] = sma - BB_STD * std

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1.0 / RSI_PERIOD, adjust=False, min_periods=RSI_PERIOD).mean()
    avg_loss = loss.ewm(alpha=1.0 / RSI_PERIOD, adjust=False, min_periods=RSI_PERIOD).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi14"] = np.where(avg_loss == 0.0, 100.0, 100.0 - (100.0 / (1.0 + rs)))

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1.0 / ATR_PERIOD, adjust=False, min_periods=ATR_PERIOD).mean()
    return out


def fetch_bars(pair: str, tf: str) -> pd.DataFrame:
    if tf == "M15":
        raw = yf.download(pair, period="10d", interval="15m", auto_adjust=False, progress=False)
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index, utc=True)
        bars = raw[["Open", "High", "Low", "Close"]].dropna()
        step = pd.Timedelta(minutes=15)
    elif tf == "H4":
        raw = yf.download(pair, period="60d", interval="1h", auto_adjust=False, progress=False)
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index, utc=True)
        agg = {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
        }
        bars = raw[["Open", "High", "Low", "Close"]].resample("4h", origin="epoch").agg(agg).dropna()
        step = pd.Timedelta(hours=4)
    elif tf == "D1":
        raw = yf.download(pair, period="120d", interval="1d", auto_adjust=False, progress=False)
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index, utc=True)
        bars = raw[["Open", "High", "Low", "Close"]].dropna()
        step = pd.Timedelta(days=1)
    else:
        return pd.DataFrame()

    now_utc = datetime.now(timezone.utc)
    bars = bars[bars.index + step <= now_utc]
    return bars


def fetch_gold_bars(tf: str) -> tuple[str, pd.DataFrame]:
    for sym in GOLD_CANDIDATES:
        bars = fetch_bars(sym, tf)
        if not bars.empty and len(bars) >= max(BB_PERIOD, RSI_PERIOD, ATR_PERIOD) + 5:
            return sym, bars
    return "", pd.DataFrame()


def evaluate_signal(row: pd.Series):
    close = float(row["Close"])
    rsi = float(row["rsi14"])
    bb_l = float(row["bb_l"])
    bb_u = float(row["bb_u"])
    atr = float(row["atr14"])

    if any(np.isnan(x) for x in [close, rsi, bb_l, bb_u, atr]) or atr <= 0:
        return None

    if close <= bb_l and rsi <= 30.0:
        direction = "LONG"
        sl = close - SL_ATR_MULT * atr
        tp = close + TP_ATR_MULT * atr
        return direction, close, sl, tp, rsi, bb_l, bb_u, atr

    if close >= bb_u and rsi >= 70.0:
        direction = "SHORT"
        sl = close + SL_ATR_MULT * atr
        tp = close - TP_ATR_MULT * atr
        return direction, close, sl, tp, rsi, bb_l, bb_u, atr

    return None


def format_message(display_name: str, is_gold: bool, tf: str, bar_ts: str, sig_tuple) -> str:
    direction, entry, sl, tp, rsi, bb_l, bb_u, atr = sig_tuple
    icon = "🟢" if direction == "LONG" else "🔴"
    dir_ar = "LONG (شراء)" if direction == "LONG" else "SHORT (بيع)"
    sl_tag = "(-1.2 ATR | -1.0R)" if direction == "LONG" else "(+1.2 ATR | -1.0R)"
    tp_tag = "(+1.8 ATR | +1.5R)" if direction == "LONG" else "(-1.8 ATR | +1.5R)"
    exp_tag = "إضافة تجريبية (غير مشمولة باختبارات سلة الفوركس السابقة)\n" if is_gold else ""

    return (
        f"{icon} إشارة جديدة | MEAN_REV_BB_RSI\n"
        f"الأداة / الزوج: {display_name}\n"
        f"{exp_tag}"
        f"الفريم: {tf}\n"
        f"الاتجاه: {dir_ar}\n"
        f"إغلاق الشمعة: {bar_ts}\n"
        f"سعر الدخول التقديري: {fmt_price(entry, is_gold)}\n"
        f"وقف الخسارة (SL): {fmt_price(sl, is_gold)}  {sl_tag}\n"
        f"جني الربح (TP): {fmt_price(tp, is_gold)}    {tp_tag}\n"
        f"المؤشرات: RSI14 = {rsi:.1f} | BB_L = {fmt_price(bb_l, is_gold)} | BB_U = {fmt_price(bb_u, is_gold)} | ATR14 = {fmt_price(atr, is_gold)}\n"
        f"نسخة تجريبية للمتابعة — ليست توصية استثمارية مباشرة"
    )


def send_telegram(token: str, chat_id: str, text: str) -> None:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(url, json={"chat_id": chat_id, "text": text}, timeout=20)
    resp.raise_for_status()


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variables.")

    tf = ACTIVE_TF if ACTIVE_TF in {"M15", "H4", "D1"} else "M15"
    state = load_state()
    targets: list[tuple[str, str, bool, pd.DataFrame]] = []

    for pair in FX_PAIRS:
        if EXCLUDE_EURAUD and pair == "EURAUD=X":
            continue
        bars = fetch_bars(pair, tf)
        targets.append((pair.replace("=X", ""), f"{tf}:{pair}", False, bars))

    if INCLUDE_GOLD:
        gold_sym, gold_bars = fetch_gold_bars(tf)
        if gold_sym:
            gold_label = "GOLD (XAUUSD)" if "XAU" in gold_sym else "GOLD (GC=F)"
            targets.append((gold_label, f"{tf}:GOLD", True, gold_bars))

    for display_name, state_key, is_gold, bars in targets:
        if bars is None or len(bars) < max(BB_PERIOD, RSI_PERIOD, ATR_PERIOD) + 5:
            continue

        ind = compute_indicators(bars).dropna()
        if ind.empty:
            continue

        last_ts = ind.index[-1]
        last_row = ind.iloc[-1]
        ts_str = last_ts.strftime("%Y-%m-%d %H:%M UTC")

        if state.get(state_key) == ts_str:
            continue

        state[state_key] = ts_str

        sig = evaluate_signal(last_row)
        if sig is not None:
            msg = format_message(display_name, is_gold, tf, ts_str, sig)
            send_telegram(token, chat_id, msg)

    save_state(state)


if __name__ == "__main__":
    main()
