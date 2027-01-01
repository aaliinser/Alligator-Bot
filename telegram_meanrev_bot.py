"""Gold XAU/USD M15 signals bot - Zein video 8, honest version (sweep + FVG + discount, 2R).

!! READ THIS BEFORE DEPLOYING !!
Tested honestly on XAUUSD M15 2020-2025 (broker spread 0.27, entry at the signal bar's close, confirmed
swing points only, closed bars only): 309 signals, -4,833, PF 0.93. It loses money. It is the least-bad rule
in that channel, but it is not profitable. This bot exists to exercise the machinery (signals, settlement,
reports) on real data, not to make money.

Rule as tested:
  * a confirmed swing low is swept (price trades through it and closes back above it),
  * an unmitigated fair value gap sits in the push away from it,
  * price is still in the discount of the last leg (below the 50% of the leg) for longs, premium for shorts,
  * entry at the close of that bar, stop beyond the swept swing or the gap, fixed 2R target.

The workflow that calls this script runs hourly, so a setup is only posted if its bar closed within the last
30 minutes (STALE_MINUTES); anything older is skipped instead of posted late.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------- data / symbols
SYMBOL_TD = "XAU/USD"
INTERVAL_TD = "15min"
SYMBOL_YF = "GC=F"

# ---------------------------------------------------------------- strategy
SWING_SPAN = 3          # a swing needs 3 bars on each side, so it is only known 3 bars later
SWEEP_WINDOW = 6        # how recently the swing must have been swept
GAP_MAX_AGE = 40        # a fair value gap stops mattering after this many bars
ATR_PERIOD = 14
RR = 2.0                # fixed 2R target, as tested
STOP_BUFFER_ATR = 0.2
MIN_RISK_ATR = 0.3
MAX_HOLD = 200          # bars before a time exit (the backtest used 200)
REPLAY_BARS = 120       # history replayed on each scan to rebuild gaps and swing lists
MIN_CANDLES_TD = 30
MIN_CANDLES_CALC = 150  # the replay needs a deep enough window

# ---------------------------------------------------------------- reports
REPORT_HOUR = 22            # daily
REPORT_MINUTE = 5
WEEKLY_REPORT_HOUR = 22     # Friday, after the week closes at 22:00
WEEKLY_REPORT_MINUTE = 10
MONTHLY_REPORT_HOUR = 22    # on the 1st
MONTHLY_REPORT_MINUTE = 15

# ---------------------------------------------------------------- sessions
LOCAL_TZ = ZoneInfo(os.getenv("MARKET_TZ", "Asia/Hebron"))
WORK_START_HOUR = 10        # signals only between 10:00 and 22:00 local
WORK_END_HOUR = 22
WEEKEND_END_HOUR = 10       # Monday 10:00 the week reopens

STATE_FILE = Path("state_fx_meanrev.json")
STALE_MINUTES = 30      # the workflow runs hourly; older setups are not posted

# TwelveData keys: environment first, embedded fallback kept as in the previous version
EMBEDDED_TD_KEY = "5d43d790ef114a7994876c0829e9fe4a"
TD_KEYS = [k.strip() for k in os.getenv("TWELVEDATA_API_KEYS", "").split(",") if k.strip()]
if not TD_KEYS:
    TD_KEYS = [EMBEDDED_TD_KEY]

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()


# ---------------------------------------------------------------- helpers
def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _normalize_ohlc_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce", utc=True)
    out = out.dropna(subset=["datetime", "open", "high", "low", "close"])
    out = out.sort_values("datetime").drop_duplicates(subset=["datetime"]).reset_index(drop=True)
    return out


def _parse_msg_id(raw_msg_id: Any) -> int | None:
    if raw_msg_id is None or isinstance(raw_msg_id, bool):
        return None
    try:
        val = int(raw_msg_id)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def load_state() -> dict[str, Any]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] state file unreadable ({exc}); starting fresh.")
    return {}


def save_state(state: dict[str, Any]) -> None:
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- data sources
def fetch_twelvedata_m15(outputsize: int = 500) -> tuple[pd.DataFrame | None, str | None]:
    for idx, key in enumerate(TD_KEYS, start=1):
        try:
            resp = requests.get(
                "https://api.twelvedata.com/time_series",
                params={
                    "symbol": SYMBOL_TD,
                    "interval": INTERVAL_TD,
                    "outputsize": outputsize,
                    "timezone": "UTC",
                    "apikey": key,
                },
                timeout=25,
            )
            data = resp.json()
            if data.get("status") == "error" or "values" not in data:
                print(f"[WARN] TwelveData key #{idx}: {data.get('message', 'no values')}")
                continue
            df = pd.DataFrame(data["values"])
            df = df.rename(columns={"datetime": "datetime"})
            df = _normalize_ohlc_df(df)
            if len(df) < MIN_CANDLES_CALC:
                print(f"[WARN] TwelveData key #{idx}: too few candles ({len(df)}).")
                continue
            return df, f"TwelveData#{idx} ({SYMBOL_TD})"
        except requests.RequestException as exc:
            print(f"[WARN] TwelveData key #{idx} network/HTTP error: {exc}")
            time.sleep(0.5)
        except ValueError as exc:
            print(f"[WARN] TwelveData key #{idx} JSON decode error: {exc}")
        except Exception as exc:
            print(f"[WARN] TwelveData key #{idx} unexpected error: {exc}")
    return None, None


def fetch_yfinance_m15() -> tuple[pd.DataFrame | None, str | None]:
    try:
        df = yf.download(SYMBOL_YF, period="5d", interval="15m", progress=False,
                         auto_adjust=False, threads=False)
        if df is None or df.empty:
            print("[WARN] yfinance returned empty dataframe.")
            return None, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(c[0]).lower().strip() for c in df.columns]
        else:
            df.columns = [str(c).lower().strip() for c in df.columns]
        df = df.reset_index()
        time_col = next((c for c in ("datetime", "date", "index") if c in df.columns), None)
        if time_col is None:
            print("[WARN] yfinance missing datetime column.")
            return None, None
        df = df.rename(columns={time_col: "datetime"})
        required = {"datetime", "open", "high", "low", "close"}
        if not required.issubset(df.columns):
            print(f"[WARN] yfinance missing OHLC columns: {required - set(df.columns)}")
            return None, None
        df = _normalize_ohlc_df(df[list(required)])
        if len(df) < MIN_CANDLES_CALC:
            print(f"[WARN] yfinance returned too few candles ({len(df)}).")
            return None, None
        return df, f"yfinance ({SYMBOL_YF})"
    except Exception as exc:
        print(f"[WARN] yfinance fallback failed: {exc}")
        return None, None


# ---------------------------------------------------------------- strategy
def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    high, low, close = out["high"], out["low"], out["close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr"] = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    window = 2 * SWING_SPAN + 1
    # a swing is only usable SWING_SPAN bars after it forms - nothing here can see the future
    out["swing_high"] = high.where(high == high.rolling(window, center=True).max()).shift(SWING_SPAN)
    out["swing_low"] = low.where(low == low.rolling(window, center=True).min()).shift(SWING_SPAN)
    return out


def find_signal(df: pd.DataFrame, now_utc: pd.Timestamp,
                max_age_minutes: int = STALE_MINUTES) -> dict[str, Any] | None:
    """Replay the recent bars, rebuild gaps and swing lists, and return the newest valid setup.

    Only CLOSED bars are considered (the caller drops the live bar), a swing point is only used once its
    confirmation bar has closed, and a setup is only returned if its bar closed within `max_age_minutes`.
    """
    if len(df) < REPLAY_BARS + 10:
        return None
    start = len(df) - REPLAY_BARS
    atr = df["atr"].to_numpy()
    high, low, close = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    times = df["datetime"].to_numpy()
    swing_high_col, swing_low_col = df["swing_high"].to_numpy(), df["swing_low"].to_numpy()

    swing_lows: list[tuple[int, float]] = []
    swing_highs: list[tuple[int, float]] = []
    gaps: list[dict[str, Any]] = []
    newest: dict[str, Any] | None = None

    for i in range(start, len(df)):
        if np.isfinite(swing_low_col[i]):
            swing_lows.append((i, float(swing_low_col[i])))
        if np.isfinite(swing_high_col[i]):
            swing_highs.append((i, float(swing_high_col[i])))
        swing_lows = swing_lows[-12:]
        swing_highs = swing_highs[-12:]

        if i >= 2:
            if low[i] > high[i - 2]:
                gaps.append({"lo": float(high[i - 2]), "hi": float(low[i]), "side": "long", "bar": i, "used": False})
            if high[i] < low[i - 2]:
                gaps.append({"lo": float(high[i]), "hi": float(low[i - 2]), "side": "short", "bar": i, "used": False})
        gaps = [g for g in gaps if i - g["bar"] <= GAP_MAX_AGE][-25:]

        a = atr[i]
        if not np.isfinite(a) or len(swing_lows) < 2 or len(swing_highs) < 2:
            continue

        swept_low = any(i - b <= SWEEP_WINDOW and low[i] <= lv and close[i] > lv for b, lv in swing_lows[:-1])
        swept_high = any(i - b <= SWEEP_WINDOW and high[i] >= hv and close[i] < hv for b, hv in swing_highs[:-1])

        leg = abs(swing_highs[-1][1] - swing_lows[-1][1])
        if leg <= 0:
            continue
        mid = (swing_highs[-1][1] + swing_lows[-1][1]) / 2.0

        setup = None
        if swept_low and close[i] < mid:
            g = next((x for x in gaps if x["side"] == "long" and not x["used"]
                      and low[i] <= x["hi"] and close[i] > x["lo"]), None)
            if g:
                stop = min(swing_lows[-1][1], g["lo"]) - STOP_BUFFER_ATR * a
                if close[i] - stop > MIN_RISK_ATR * a:
                    setup = {"side": "BUY", "entry": float(close[i]), "stop": float(stop),
                             "target": float(close[i] + RR * (close[i] - stop)),
                             "candle": times[i], "atr": float(a)}
                    g["used"] = True
        elif swept_high and close[i] > mid:
            g = next((x for x in gaps if x["side"] == "short" and not x["used"]
                      and high[i] >= x["lo"] and close[i] < x["hi"]), None)
            if g:
                stop = max(swing_highs[-1][1], g["hi"]) + STOP_BUFFER_ATR * a
                if stop - close[i] > MIN_RISK_ATR * a:
                    setup = {"side": "SELL", "entry": float(close[i]), "stop": float(stop),
                             "target": float(close[i] - RR * (stop - close[i])),
                             "candle": times[i], "atr": float(a)}
                    g["used"] = True

        if setup is not None:
            bar_close = pd.Timestamp(times[i]) + pd.Timedelta(minutes=15)
            age = (now_utc - bar_close).total_seconds() / 60.0
            setup["age_minutes"] = round(age, 1)
            if age <= max_age_minutes:
                newest = setup

    return newest


# ---------------------------------------------------------------- telegram
def _post_telegram(payload: dict[str, Any]) -> tuple[bool, int | None, str]:
    try:
        resp = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                             json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if data.get("ok"):
            return True, _parse_msg_id(data.get("result", {}).get("message_id")), ""
        return False, None, str(data.get("description", "unknown telegram error"))
    except Exception as exc:
        return False, None, str(exc)


def send_telegram(text: str, reply_to_message_id: int | None = None) -> int | None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[INFO] Telegram env vars missing; printing message:\n" + text)
        return None
    payload: dict[str, Any] = {"chat_id": TELEGRAM_CHAT_ID, "text": text}
    valid_reply = _parse_msg_id(reply_to_message_id)
    if valid_reply is not None:
        payload["reply_to_message_id"] = valid_reply
    ok, msg_id, err = _post_telegram(payload)
    if ok:
        return msg_id
    if valid_reply is not None:
        print(f"[WARN] Telegram reply failed ({err}); retrying without reply_to_message_id.")
        payload.pop("reply_to_message_id", None)
        ok2, msg_id2, err2 = _post_telegram(payload)
        if ok2:
            return msg_id2
        print(f"[WARN] Telegram fallback send failed: {err2}")
        return None
    print(f"[WARN] Telegram send failed: {err}")
    return None


def format_signal_message(sig: dict[str, Any], stamp: str, bias: str, source_label: str) -> str:
    arrow = "🟢 شراء" if sig["side"] == "BUY" else "🔴 بيع"
    risk = abs(sig["entry"] - sig["stop"])
    return (
        f"📣 إشارة جديدة — ذهب M15\n"
        f"━━━━━━━━━━━━━━━\n"
        f"الاتجاه: {arrow}\n"
        f"سعر الدخول: {sig['entry']:.2f}\n"
        f"وقف الخسارة: {sig['stop']:.2f}  (مسافة {risk:.2f})\n"
        f"الهدف (2R): {sig['target']:.2f}\n"
        f"عمر الإشارة: {bias}\n"
        f"المصدر: {source_label}\n"
        f"🗓 {stamp} ({LOCAL_TZ.key})"
    )


def format_close_message(reason: str, side: str, entry: float, exit_price: float,
                         pnl_r: float, bars_held: int, stamp: str) -> str:
    if reason == "TP_HIT":
        header = "✅ مبروك الصفقة ربحت — ذهب M15"
        result = f"النتيجة: تحقيق الهدف (TP_HIT) 🟢  +{pnl_r:.2f}R"
    elif reason == "SL_HIT":
        header = "❌ للأسف الصفقة خسرت — ذهب M15"
        result = f"النتيجة: وقف خسارة (SL_HIT) 🔴  {pnl_r:.2f}R"
    else:
        header = "⏱️ انتهى وقت الصفقة — ذهب M15"
        result = f"النتيجة: إغلاق زمني ({bars_held}/{MAX_HOLD}) 🟡  {pnl_r:+.2f}R"
    side_ar = "شراء" if side == "BUY" else "بيع"
    return (
        f"{header}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"الاتجاه: {side_ar}\n"
        f"الدخول: {entry:.2f}\n"
        f"الخروج: {exit_price:.2f}\n"
        f"{result}\n"
        f"🗓 {stamp} ({LOCAL_TZ.key})"
    )


# ---------------------------------------------------------------- trade tracking
def evaluate_active_trade(trade: dict[str, Any], df: pd.DataFrame, source_label: str) -> tuple[dict[str, Any], bool]:
    """Walk the closed bars after the entry bar; stop and target are checked bar by bar, stop first."""
    entry_time = pd.Timestamp(trade["entry_time"])
    after = df[df["datetime"] > entry_time]
    if after.empty:
        return trade, False
    side = trade["side"]
    stop, target, entry = float(trade["stop"]), float(trade["target"]), float(trade["entry"])
    risk = abs(entry - stop)
    for bars_held, (_, bar) in enumerate(after.iterrows(), start=1):
        if side == "BUY":
            if bar["low"] <= stop:
                return _close(trade, "SL_HIT", stop, bars_held, risk)
            if bar["high"] >= target:
                return _close(trade, "TP_HIT", target, bars_held, risk)
        else:
            if bar["high"] >= stop:
                return _close(trade, "SL_HIT", stop, bars_held, risk)
            if bar["low"] <= target:
                return _close(trade, "TP_HIT", target, bars_held, risk)
        if bars_held >= MAX_HOLD:
            return _close(trade, "TIME_EXIT", float(bar["close"]), bars_held, risk)
    trade["bars_seen"] = len(after)
    return trade, False


def _close(trade: dict[str, Any], reason: str, exit_price: float, bars_held: int, risk: float) -> tuple[dict[str, Any], bool]:
    entry = float(trade["entry"])
    pnl = (exit_price - entry) if trade["side"] == "BUY" else (entry - exit_price)
    pnl_r = pnl / risk if risk else 0.0
    stamp = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    msg = format_close_message(reason, trade["side"], entry, exit_price, pnl_r, bars_held, stamp)
    send_telegram(msg, reply_to_message_id=_parse_msg_id(trade.get("message_id")))
    trade.update({"closed": True, "reason": reason, "exit": exit_price,
                  "pnl_r": round(pnl_r, 4), "bars_held": bars_held,
                  "closed_at": datetime.now(LOCAL_TZ).isoformat(timespec="seconds")})
    print(f"[OK] trade closed: {reason} {pnl_r:+.2f}R after {bars_held} bars")
    return trade, True


# ---------------------------------------------------------------- market guard
def session_status(now_local: datetime) -> tuple[str, str]:
    """Which mode the bot is in right now: 'weekend', 'night' or 'open', plus the note to show."""
    weekday = now_local.weekday()          # Monday 0 ... Sunday 6
    hour = now_local.hour + now_local.minute / 60.0
    # weekend: Friday 22:00 -> Monday 10:00
    if weekday == 4 and hour >= WORK_END_HOUR:
        return "weekend", "الجمعة مساءً - السوق مغلق حتى الاثنين 10:00"
    if weekday in (5, 6):
        return "weekend", "عطلة نهاية الأسبوع - السوق مغلق حتى الاثنين 10:00"
    if weekday == 0 and hour < WEEKEND_END_HOUR:
        return "weekend", "صباح الاثنين - السوق يفتح الساعة 10:00"
    # nightly ban outside working hours
    if hour < WORK_START_HOUR:
        return "night", f"خارج ساعات العمل - البوت يعود الساعة {WORK_START_HOUR}:00"
    if hour >= WORK_END_HOUR:
        return "night", f"انتهت ساعات العمل - البوت يعود غداً الساعة {WORK_START_HOUR}:00"
    return "open", ""


def handle_session(state: dict[str, Any], now_local: datetime) -> bool:
    """One clear notice per ban period, never a repeat. Returns True when the bot should stay quiet."""
    mode, note = session_status(now_local)
    today = now_local.date().isoformat()
    stamp = now_local.strftime("%Y-%m-%d %H:%M")

    if mode == "weekend":
        # one message per weekend, not one per day of it
        weekend_key = (now_local - timedelta(days=(now_local.weekday() - 4) % 7)).date().isoformat()
        if state.get("weekend_ban_notified") != weekend_key:
            msg = (f"🔴 إغلاق السوق — ذهب M15\n"
                   f"━━━━━━━━━━━━━━━\n"
                   f"الحالة: {note}\n"
                   f"لا إشارات حتى إعادة الفتح\n"
                   f"🗓 {stamp} ({LOCAL_TZ.key})")
            if send_telegram(msg) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
                state["weekend_ban_notified"] = weekend_key
                state["night_ban_notified"] = None
                state["session_open_notified"] = None
                save_state(state)
        return True

    if mode == "night":
        if state.get("night_ban_notified") != today:
            msg = (f"🌙 حظر ليلي — ذهب M15\n"
                   f"━━━━━━━━━━━━━━━\n"
                   f"الحالة: {note}\n"
                   f"🗓 {stamp} ({LOCAL_TZ.key})")
            if send_telegram(msg) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
                state["night_ban_notified"] = today
                save_state(state)
        return True

    # open: clear the ban flags and confirm once per day that the bot is back at work
    changed = False
    if state.get("weekend_ban_notified"):
        state["weekend_ban_notified"] = None
        changed = True
    if state.get("night_ban_notified"):
        state["night_ban_notified"] = None
        changed = True
    if state.get("session_open_notified") != today:
        msg = (f"🟢 البوت يعمل — ذهب M15\n"
               f"━━━━━━━━━━━━━━━\n"
               f"الحالة: داخل ساعات العمل ({WORK_START_HOUR}:00 - {WORK_END_HOUR}:00)\n"
               f"الزوج: {SYMBOL_TD} | الفريم: M15\n"
               f"🗓 {stamp} ({LOCAL_TZ.key})")
        if send_telegram(msg) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
            state["session_open_notified"] = today
            changed = True
    if changed:
        save_state(state)
    return False


def _manual_run_requested() -> bool:
    """A manual notice only when the workflow says so AND GitHub agrees the event was a dispatch."""
    flag = os.getenv("MANUAL_RUN", "").strip().lower() in ("1", "true", "yes", "on")
    event = os.getenv("GITHUB_EVENT_NAME", "").strip().lower()
    if event and event != "workflow_dispatch":
        return False
    return flag


def notify_manual_start(state: dict[str, Any], now_local: datetime) -> None:
    """Manual runs only, and at most once a day: repeated dispatches must not spam the channel."""
    today = now_local.date().isoformat()
    if state.get("last_manual_notice") == today:
        print("[OK] manual notice already sent today; staying quiet.")
        return
    stamp = now_local.strftime("%Y-%m-%d %H:%M")
    mode, note = session_status(now_local)
    msg = (f"✅ تم تشغيل البوت يدوياً — ذهب M15\n"
           f"━━━━━━━━━━━━━━━\n"
           f"الاستراتيجية: سحب سيولة + فجوة سعرية + ديسكاونت (هدف 2R)\n"
           f"الحالة الآن: {'السوق مفتوح — يراقب الإشارات' if mode == 'open' else note}\n"
           f"🗓 {stamp} ({LOCAL_TZ.key})")
    if send_telegram(msg) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        state["last_manual_notice"] = today
        save_state(state)


def _closed_between(trades: list[dict[str, Any]], start: datetime, end: datetime) -> list[dict[str, Any]]:
    out = []
    for t in trades:
        try:
            when = datetime.fromisoformat(t["closed_at"])
        except (KeyError, ValueError):
            continue
        if start <= when < end:
            out.append(t)
    return out


def _report_block(title: str, trades: list[dict[str, Any]]) -> str:
    n = len(trades)
    wins = sum(1 for t in trades if t.get("pnl_r", 0) > 0)
    losses = sum(1 for t in trades if t.get("pnl_r", 0) < 0)
    net_r = sum(t.get("pnl_r", 0) for t in trades)
    win_rate = (100.0 * wins / n) if n else 0.0
    return (f"{title}\n"
            f"الصفقات: {n} | ربح: {wins} | خسارة: {losses}\n"
            f"نسبة الفوز: {win_rate:.1f}%\n"
            f"صافي R: {net_r:+.2f}")


def maybe_send_reports(state: dict[str, Any], now_local: datetime) -> None:
    """Daily at 22:05, weekly on Friday at 22:10, monthly on the 1st at 22:15. Each posts once."""
    trades = state.get("closed_trades", [])
    today = now_local.date().isoformat()
    stamp = now_local.strftime("%Y-%m-%d %H:%M")
    minute_now = now_local.hour * 60 + now_local.minute

    def due(hour: int, minute: int) -> bool:
        return minute_now >= hour * 60 + minute

    # ---- daily
    if due(REPORT_HOUR, REPORT_MINUTE) and state.get("last_daily_report") != today:
        day_start = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        msg = ("📊 التقرير اليومي — ذهب M15\n"
               "━━━━━━━━━━━━━━━\n"
               + _report_block("اليوم:", _closed_between(trades, day_start, now_local + timedelta(minutes=1)))
               + f"\n🗓 {stamp} ({LOCAL_TZ.key})")
        if send_telegram(msg) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
            state["last_daily_report"] = today
            save_state(state)

    # ---- weekly (Friday, after the 22:00 close)
    week_key = f"{now_local.isocalendar().year}-W{now_local.isocalendar().week:02d}"
    if (now_local.weekday() == 4 and due(WEEKLY_REPORT_HOUR, WEEKLY_REPORT_MINUTE)
            and state.get("last_weekly_report") != week_key):
        week_start = now_local.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=4)
        msg = ("📊 التقرير الأسبوعي — ذهب M15\n"
               "━━━━━━━━━━━━━━━\n"
               + _report_block("هذا الأسبوع:", _closed_between(trades, week_start, now_local + timedelta(minutes=1)))
               + f"\n🗓 {stamp} ({LOCAL_TZ.key})")
        if send_telegram(msg) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
            state["last_weekly_report"] = week_key
            save_state(state)

    # ---- monthly (1st)
    month_key = f"{now_local.year}-{now_local.month:02d}"
    if (now_local.day == 1 and due(MONTHLY_REPORT_HOUR, MONTHLY_REPORT_MINUTE)
            and state.get("last_monthly_report") != month_key):
        prev_month_end = now_local.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        prev_month_start = (prev_month_end - timedelta(days=1)).replace(day=1)
        msg = ("📊 التقرير الشهري — ذهب M15\n"
               "━━━━━━━━━━━━━━━\n"
               + _report_block("الشهر الماضي:", _closed_between(trades, prev_month_start, prev_month_end))
               + f"\n🗓 {stamp} ({LOCAL_TZ.key})")
        if send_telegram(msg) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
            state["last_monthly_report"] = month_key
            save_state(state)


def main() -> int:
    state = load_state()
    now_local = datetime.now(LOCAL_TZ)

    manual = _manual_run_requested()
    print(f"[INFO] trigger: event={os.getenv('GITHUB_EVENT_NAME', 'local') or 'local'} "
          f"MANUAL_RUN={os.getenv('MANUAL_RUN', '') or 'unset'} -> manual={manual}")
    if manual:
        notify_manual_start(state, now_local)

    if handle_session(state, now_local):
        print(f"[OK] session gate: {session_status(now_local)[0]} - staying quiet.")
        maybe_send_reports(state, now_local)
        return 0

    df, source = fetch_twelvedata_m15(outputsize=500)
    if df is None:
        df, source = fetch_yfinance_m15()
    if df is None or len(df) < MIN_CANDLES_CALC:
        print("[ERROR] No valid market data available from any provider.")
        return 1

    # only closed bars: drop the bar that is still forming
    now_utc = pd.Timestamp.utcnow().tz_localize("UTC") if pd.Timestamp.utcnow().tzinfo is None else pd.Timestamp.utcnow()
    bar_span = pd.Timedelta(minutes=15)
    df = df[df["datetime"] + bar_span <= now_utc].reset_index(drop=True)
    if len(df) < MIN_CANDLES_CALC:
        print("[WARN] not enough closed candles after dropping the live bar.")
        return 0

    df = _add_indicators(df)

    active = state.get("active_trade")
    if isinstance(active, dict):
        updated, closed = evaluate_active_trade(active, df, source or "unknown")
        if closed:
            state.setdefault("closed_trades", []).append(
                {k: updated[k] for k in ("side", "entry", "exit", "reason", "pnl_r", "bars_held", "closed_at")})
            state["active_trade"] = None
        else:
            state["active_trade"] = updated
        save_state(state)
        maybe_send_reports(state, now_local)
        print("tracking active trade — no new signal this run")
        return 0

    sig = find_signal(df, now_utc)
    if sig is None:
        print(f"[OK] checked {source} at {df['datetime'].iloc[-1]} — no setup.")
        maybe_send_reports(state, now_local)
        return 0

    bias_ar = f"اكتمل قبل {sig.get('age_minutes', 0):.0f} دقيقة"
    stamp = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    msg = format_signal_message(sig, stamp, bias_ar, source or "unknown")
    msg_id = send_telegram(msg)

    state["active_trade"] = {
        "side": sig["side"], "entry": sig["entry"], "stop": sig["stop"], "target": sig["target"],
        "entry_time": pd.Timestamp(sig["candle"]).isoformat(),
        "message_id": msg_id, "opened_at": datetime.now(LOCAL_TZ).isoformat(timespec="seconds"),
    }
    state["last_signal"] = {**sig, "candle": pd.Timestamp(sig["candle"]).isoformat()}
    save_state(state)
    print(f"[OK] signal sent: {sig['side']} entry {sig['entry']:.2f} stop {sig['stop']:.2f} target {sig['target']:.2f}")
    maybe_send_reports(state, now_local)
    return 0


if __name__ == "__main__":
    sys.exit(main())
