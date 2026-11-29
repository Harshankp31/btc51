from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="BTC FVG + 0.5 Fib", layout="wide")
st.title("BTCUSDT — 15m 200 EMA + 3m FVG & 0.5 Fib (1:2.5 RR)")

EMA_LEN = 200
RR_MULT = 2.5

mode = st.selectbox("Mode", ["Backtest", "Live Paper Monitor"], index=0)
days_opt = st.selectbox("Lookback Days", [7, 14, 30, 60], index=2)
swing_win = st.slider("Swing Lookback (3m candles)", 8, 40, 20, step=2)
fib_tol = st.slider("0.5 Fib Tolerance (pts)", 20, 500, 150, step=10)
min_sl = st.number_input("Min SL (pts)", min_value=50.0, value=150.0, step=50.0)
max_sl = st.number_input("Max SL Cap (pts)", min_value=100.0, value=1200.0, step=50.0)
cap_start = st.number_input("Capital ($)", min_value=100.0, value=10000.0, step=500.0)
qty_btc = st.number_input("Qty (BTC)", min_value=0.001, value=0.1, step=0.01)
run_btn = st.button("Run BTC Strategy", type="primary")


def make_3m_df(dt_series, o_arr, h_arr, l_arr, c_arr):
  raw = pd.DataFrame({
      "dt": pd.to_datetime(dt_series, utc=True).tz_convert(None),
      "o": pd.to_numeric(o_arr, errors="coerce"),
      "h": pd.to_numeric(h_arr, errors="coerce"),
      "l": pd.to_numeric(l_arr, errors="coerce"),
      "c": pd.to_numeric(c_arr, errors="coerce"),
  }).dropna()
  if raw.empty:
    return pd.DataFrame(columns=["dt", "o", "h", "l", "c"])
  raw = raw.sort_values("dt").drop_duplicates("dt").set_index("dt")
  m3 = raw.resample("3min").agg({
      "o": "first",
      "h": "max",
      "l": "min",
      "c": "last",
  }).dropna()
  return m3.reset_index()


def fetch_binance_3m(n_days):
  limit_bars = min(int(n_days) * 480, 1000)
  url = "https://api.binance.com/api/v3/klines"
  resp = requests.get(
      url,
      params={"symbol": "BTCUSDT", "interval": "3m", "limit": limit_bars},
      timeout=7,
  )
  if resp.status_code != 200:
    return None
  data = resp.json()
  if not isinstance(data, list) or len(data) < 250:
    return None
  rows = [[x[0], x[1], x[2], x[3], x[4]] for x in data if len(x) >= 5]
  kdf = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c"])
  dt_s = pd.to_datetime(pd.to_numeric(kdf["t"], errors="coerce"), unit="ms", utc=True)
  m3 = make_3m_df(dt_s, kdf["o"], kdf["h"], kdf["l"], kdf["c"])
  return m3 if len(m3) >= 250 else None


def sim_btc_3m(n_days):
  n_bars = min(int(n_days) * 480, 12000)
  rng = np.random.default_rng(305 + int(n_days))
  idx = pd.date_range(end=datetime.now(timezone.utc), periods=n_bars, freq="3min")
  close = 72000.0 + np.cumsum(rng.normal(0.0, 150.0, size=n_bars))
  close = np.maximum(close, 10000.0)
  open_p = np.roll(close, 1)
  open_p[0] = close[0]
  high = np.maximum(open_p, close) + rng.uniform(35.0, 240.0, size=n_bars)
  low = np.minimum(open_p, close) - rng.uniform(35.0, 240.0, size=n_bars)
  return make_3m_df(idx, open_p, high, low, close)


def load_btc_data(n_days):
  try:
    real_3m = fetch_binance_3m(n_days)
    if real_3m is not None and len(real_3m) >= 250:
      return real_3m, f"Binance BTCUSDT 3m ({len(real_3m)} bars)"
  except Exception:
    pass
  fake_3m = sim_btc_3m(n_days)
  return fake_3m, f"Simulated BTCUSDT 3m ({len(fake_3m)} bars)"


def find_buy_entry(i, o, h, l, c, sw_win, tol):
  if i < sw_win + 6:
    return None
  g_idx = i - 4
  r1, r2, r3 = i - 3, i - 2, i - 1
  pattern_ok = (
      c[g_idx] > o[g_idx]
      and c[r1] < o[r1]
      and c[r2] < o[r2]
      and c[r3] < o[r3]
  )
  if not pattern_ok:
    return None

  has_bull_fvg = any(h[k - 2] < l[k] for k in range(max(3, i - sw_win), g_idx))
  if not has_bull_fvg:
    return None

  sw_low = float(np.min(l[i - sw_win : i]))
  sw_high = float(np.max(h[i - sw_win : i]))
  if sw_high <= sw_low:
    return None

  fib_05 = sw_low + 0.5 * (sw_high - sw_low)
  near_05 = (
      abs(float(np.min(l[g_idx : i])) - fib_05) <= tol
      or abs(float(c[r3]) - fib_05) <= tol
  )
  if near_05 and h[i] > h[g_idx]:
    return float(h[g_idx]), sw_low
  return None


def find_sell_entry(i, o, h, l, c, sw_win, tol):
  if i < sw_win + 6:
    return None
  r_idx = i - 4
  g1, g2, g3 = i - 3, i - 2, i - 1
  pattern_ok = (
      c[r_idx] < o[r_idx]
      and c[g1] > o[g1]
      and c[g2] > o[g2]
      and c[g3] > o[g3]
  )
  if not pattern_ok:
    return None

  has_bear_fvg = any(l[k - 2] > h[k] for k in range(max(3, i - sw_win), r_idx))
  if not has_bear_fvg:
    return None

  sw_high = float(np.max(h[i - sw_win : i]))
  sw_low = float(np.min(l[i - sw_win : i]))
  if sw_high <= sw_low:
    return None

  fib_05 = sw_high - 0.5 * (sw_high - sw_low)
  near_05 = (
      abs(float(np.max(h[r_idx : i])) - fib_05) <= tol
      or abs(float(c[g3]) - fib_05) <= tol
  )
  if near_05 and l[i] < l[r_idx]:
    return float(l[r_idx]), sw_high
  return None


def run_strategy(df, sw_win, tol, sl_min, sl_max, start_bal, qty):
  if df is None or len(df) < sw_win + 10:
    return pd.DataFrame(), float(start_bal), "None (Insufficient Data)", "N/A"

  m15 = df.set_index("dt").resample("15min").agg({"c": "last"}).dropna()
  m15["ema200"] = m15["c"].ewm(span=EMA_LEN, adjust=False).mean()
  m15["up"] = (m15["c"] > m15["ema200"]).shift(1)
  trend_map = {pd.Timestamp(k): bool(v) for k, v in m15["up"].dropna().items()}

  o = df["o"].tolist()
  h = df["h"].tolist()
  l = df["l"].tolist()
  c = df["c"].tolist()
  dt_str = df["dt"].dt.strftime("%Y-%m-%d %H:%M").tolist()
  m15_keys = df["dt"].dt.floor("15min").tolist()

  logs = []
  bal = float(start_bal)
  in_pos = False
  side = ""
  entry_px = 0.0
  sl_px = 0.0
  tp_px = 0.0
  sl_dist = 0.0

  for i in range(sw_win + 8, len(df)):
    if in_pos:
      hit_sl = (l[i] <= sl_px) if side == "BUY" else (h[i] >= sl_px)
      hit_tp = (h[i] >= tp_px) if side == "BUY" else (l[i] <= tp_px)
      if hit_sl:
        pts = -sl_dist
        pnl = pts * qty
        bal += pnl
        logs.append({
            "Time": dt_str[i],
            "Side": side,
            "Entry": round(entry_px, 1),
            "SL": round(sl_px, 1),
            "TP": round(tp_px, 1),
            "Result": "SL",
            "Pts": round(pts, 1),
            "PnL ($)": round(pnl, 2),
            "Balance ($)": round(bal, 2),
        })
        in_pos = False
      elif hit_tp:
        pts = sl_dist * RR_MULT
        pnl = pts * qty
        bal += pnl
        logs.append({
            "Time": dt_str[i],
            "Side": side,
            "Entry": round(entry_px, 1),
            "SL": round(sl_px, 1),
            "TP": round(tp_px, 1),
            "Result": "TP_2.5R",
            "Pts": round(pts, 1),
            "PnL ($)": round(pnl, 2),
            "Balance ($)": round(bal, 2),
        })
        in_pos = False
      continue

    bias_up = trend_map.get(m15_keys[i])
    if bias_up is None:
      continue

    if bias_up:
      sig = find_buy_entry(i, o, h, l, c, sw_win, tol)
      if sig is not None:
        ep, raw_sl = sig
        raw_d = ep - raw_sl
        if raw_d >= sl_min:
          d_use = min(sl_max, raw_d)
          in_pos, side = True, "BUY"
          entry_px = ep
          sl_px = ep - d_use
          tp_px = ep + (d_use * RR_MULT)
          sl_dist = d_use
    else:
      sig = find_sell_entry(i, o, h, l, c, sw_win, tol)
      if sig is not None:
        ep, raw_sl = sig
        raw_d = raw_sl - ep
        if raw_d >= sl_min:
          d_use = min(sl_max, raw_d)
          in_pos, side = True, "SELL"
          entry_px = ep
          sl_px = ep + d_use
          tp_px = ep - (d_use * RR_MULT)
          sl_dist = d_use

  active_info = (
      f"{side} @ {round(entry_px, 1)} | SL {round(sl_px, 1)} | TP {round(tp_px, 1)}"
      if in_pos
      else "None (Flat)"
  )
  last_b = trend_map.get(m15_keys[-1]) if m15_keys else None
  bias_info = (
      "BUY (15m > 200EMA)"
      if last_b is True
      else ("SELL (15m < 200EMA)" if last_b is False else "N/A")
  )
  return pd.DataFrame(logs), bal, active_info, bias_info


if run_btn:
  df, src = load_btc_data(int(days_opt))
  res, end_bal, active_txt, bias_txt = run_strategy(
      df,
      int(swing_win),
      int(fib_tol),
      float(min_sl),
      float(max_sl),
      float(cap_start),
      float(qty_btc),
  )
  st.caption(
      f"Mode: {mode} | Source: {src} | Trend: {bias_txt} | Active: {active_txt}"
  )
  if res.empty:
    st.info(f"Aa window ma koi closed trade nathi. Active: {active_txt}")
  else:
    wins = int((res["Pts"] > 0).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trades", len(res))
    c2.metric("Win Rate %", round(wins / len(res) * 100, 1))
    c3.metric("Net Points", round(float(res["Pts"].sum()), 1))
    c4.metric("Final Balance ($)", round(end_bal, 2))
    st.dataframe(res.tail(50), hide_index=True, use_container_width=True)