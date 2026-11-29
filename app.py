from datetime import datetime, timezone
import numpy as np, pandas as pd, requests, streamlit as st

st.set_page_config(page_title="BTC 200EMA + FVG + 0.5 Fib", layout="wide")
st.title("BTCUSDT — 15m 200 EMA + 3m FVG & 0.5 Fib (1:2.5 RR)")

EMA_LEN = 200
RR_MULT = 2.5

mode = st.selectbox("Mode", ["Backtest", "Live Paper Monitor"], index=0)
days_opt = st.selectbox("History Window (Days)", [7, 14, 30, 60], index=2)
swing_win = st.slider("Swing Lookback Candles (3m)", 8, 40, 20, step=2)
fib_tol = st.slider("0.5 Fib Zone Tolerance (pts)", 20, 400, 120, step=10)
min_sl_pts = st.number_input("Min SL Points", min_value=50.0, value=150.0, step=50.0)
max_sl_pts = st.number_input("Max SL Cap Points", min_value=100.0, value=1000.0, step=50.0)
cap_start = st.number_input("Virtual Capital (USD)", min_value=100.0, value=10000.0, step=500.0)
qty_btc = st.number_input("Position Size (BTC)", min_value=0.001, value=0.1, step=0.01)
run_btn = st.button("Run BTC Strategy", type="primary")


def build_3m_df(ts_arr, o_arr, h_arr, l_arr, c_arr):
  idx = pd.to_datetime(ts_arr, unit="s", utc=True)
  raw = pd.DataFrame({
      "o": pd.to_numeric(o_arr, errors="coerce"),
      "h": pd.to_numeric(h_arr, errors="coerce"),
      "l": pd.to_numeric(l_arr, errors="coerce"),
      "c": pd.to_numeric(c_arr, errors="coerce"),
  }, index=idx).dropna().sort_index()
  raw = raw[~raw.index.duplicated(keep="last")]
  m3 = raw.resample("3min").agg({"o": "first", "h": "max", "l": "min", "c": "last"}).dropna()
  if len(m3) < 250:
    return None
  return pd.DataFrame({
      "dt": m3.index.tz_localize(None),
      "o": m3["o"].astype(float).values,
      "h": m3["h"].astype(float).values,
      "l": m3["l"].astype(float).values,
      "c": m3["c"].astype(float).values,
  }).reset_index(drop=True)


def try_binance_3m(n_days):
  limit_bars = min(n_days * 480, 1000)
  url = "https://api.binance.com/api/v3/klines"
  r = requests.get(url, params={"symbol": "BTCUSDT", "interval": "3m", "limit": limit_bars}, timeout=6)
  if r.status_code != 200 or not r.json():
    return None
  rows = [[x[0], x[1], x[2], x[3], x[4]] for x in r.json()]
  df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c"])
  ts_arr = (pd.to_numeric(df["t"], errors="coerce").fillna(0).astype("int64") // 1000).tolist()
  return build_3m_df(ts_arr, df["o"], df["h"], df["l"], df["c"])


def fallback_btc_3m(n_days):
  n_bars = min(n_days * 480, 12000)
  rng = np.random.default_rng(200 + n_days)
  idx = pd.date_range(end=datetime.now(timezone.utc), periods=n_bars, freq="3min")
  close = 68000.0 + np.cumsum(rng.normal(0.0, 140.0, size=n_bars))
  open_p = np.roll(close, 1)
  open_p[0] = close[0]
  high = np.maximum(open_p, close) + rng.uniform(30.0, 220.0, size=n_bars)
  low = np.minimum(open_p, close) - rng.uniform(30.0, 220.0, size=n_bars)
  return build_3m_df(idx.astype("int64") // 10**9, open_p, high, low, close)


def load_btc_3m(n_days):
  try:
    d = try_binance_3m(n_days)
    if d is not None and len(d) >= 250:
      return d, f"Binance BTCUSDT 3m ({len(d)} bars)"
  except Exception:
    pass
  return fallback_btc_3m(n_days), f"Fallback BTCUSDT 3m ({n_days}d)"


def check_buy_setup(i, o, h, l, c, sw_win, tol):
  # Need at least 1st green + 3 red candles before current candle i:
  # pattern ends at i-1 (3rd red), i-2 (2nd red), i-3 (1st red), i-4 (1st green)
  if i < sw_win + 6:
    return None
  g_idx = i - 4
  r1, r2, r3 = i - 3, i - 2, i - 1
  is_1g_3r = (
      c[g_idx] > o[g_idx]
      and c[r1] < o[r1]
      and c[r2] < o[r2]
      and c[r3] < o[r3]
  )
  if not is_1g_3r:
    return None

  # Check recent bullish FVG in window before pattern
  has_bull_fvg = False
  for k in range(max(3, i - sw_win), g_idx):
    if h[k - 2] < l[k]:
      has_bull_fvg = True
      break
  if not has_bull_fvg:
    return None

  sw_low = float(np.min(l[i - sw_win : i]))
  sw_high = float(np.max(h[i - sw_win : i]))
  if sw_high <= sw_low:
    return None

  fib_05 = sw_low + 0.5 * (sw_high - sw_low)
  near_05 = abs(float(np.min(l[g_idx : i])) - fib_05) <= tol or abs(float(c[r3]) - fib_05) <= tol
  break_1g_high = h[i] > h[g_idx]
  if near_05 and break_1g_high:
    entry_px = float(h[g_idx])
    sl_px = sw_low
    return entry_px, sl_px
  return None


def check_sell_setup(i, o, h, l, c, sw_win, tol):
  # Reverse: 1st red + 3 green candles before i:
  # r_idx = i-4 (1st red), g1, g2, g3 = i-3, i-2, i-1
  if i < sw_win + 6:
    return None
  r_idx = i - 4
  g1, g2, g3 = i - 3, i - 2, i - 1
  is_1r_3g = (
      c[r_idx] < o[r_idx]
      and c[g1] > o[g1]
      and c[g2] > o[g2]
      and c[g3] > o[g3]
  )
  if not is_1r_3g:
    return None

  # Check recent bearish FVG in window before pattern
  has_bear_fvg = False
  for k in range(max(3, i - sw_win), r_idx):
    if l[k - 2] > h[k]:
      has_bear_fvg = True
      break
  if not has_bear_fvg:
    return None

  sw_high = float(np.max(h[i - sw_win : i]))
  sw_low = float(np.min(l[i - sw_win : i]))
  if sw_high <= sw_low:
    return None

  fib_05 = sw_high - 0.5 * (sw_high - sw_low)
  near_05 = abs(float(np.max(h[r_idx : i])) - fib_05) <= tol or abs(float(c[g3]) - fib_05) <= tol
  break_1r_low = l[i] < l[r_idx]
  if near_05 and break_1r_low:
    entry_px = float(l[r_idx])
    sl_px = sw_high
    return entry_px, sl_px
  return None


def run_btc_sim(df, sw_win, tol, sl_min, sl_max, start_bal, q_size):
  m15 = df.set_index("dt").resample("15min").agg({"c": "last"}).dropna()
  m15["ema200"] = m15["c"].ewm(span=EMA_LEN, adjust=False).mean()
  m15["up_trend"] = (m15["c"] > m15["ema200"]).shift(1)
  trend_map = {pd.Timestamp(k): bool(v) for k, v in m15["up_trend"].dropna().items()}

  o, h, l, c = df["o"].tolist(), df["h"].tolist(), df["l"].tolist(), df["c"].tolist()
  dt_lbls = df["dt"].dt.strftime("%Y-%m-%d %H:%M").tolist()
  m15_keys = df["dt"].dt.floor("15min").tolist()

  logs = []
  bal = float(start_bal)
  in_p, side, entry_px, sl_px, tp_px, sl_dist = False, "", 0.0, 0.0, 0.0, 0.0

  for i in range(sw_win + 8, len(df)):
    if in_p:
      hit_sl = (l[i] <= sl_px) if side == "BUY" else (h[i] >= sl_px)
      hit_tp = (h[i] >= tp_px) if side == "BUY" else (l[i] <= tp_px)
      if hit_sl:
        pts = -sl_dist
        pnl = pts * q_size
        bal += pnl
        logs.append({
            "DateTime": dt_lbls[i],
            "Side": side,
            "Entry": round(entry_px, 1),
            "SL": round(sl_px, 1),
            "TP (1:2.5)": round(tp_px, 1),
            "Status": "SL",
            "Pts": round(pts, 1),
            "PnL ($)": round(pnl, 2),
            "Balance ($)": round(bal, 2),
        })
        in_p = False
      elif hit_tp:
        pts = sl_dist * RR_MULT
        pnl = pts * q_size
        bal += pnl
        logs.append({
            "DateTime": dt_lbls[i],
            "Side": side,
            "Entry": round(entry_px, 1),
            "SL": round(sl_px, 1),
            "TP (1:2.5)": round(tp_px, 1),
            "Status": "TARGET_2.5R",
            "Pts": round(pts, 1),
            "PnL ($)": round(pnl, 2),
            "Balance ($)": round(bal, 2),
        })
        in_p = False
      continue

    up_bias = trend_map.get(m15_keys[i])
    if up_bias is None:
      continue

    if up_bias:
      sig = check_buy_setup(i, o, h, l, c, sw_win, tol)
      if sig:
        ep, raw_sl = sig
        raw_dist = ep - raw_sl
        if raw_dist >= sl_min:
          s_dist = min(sl_max, raw_dist)
          in_p, side = True, "BUY"
          entry_px = ep
          sl_px = ep - s_dist
          tp_px = ep + (s_dist * RR_MULT)
          sl_dist = s_dist
    else:
      sig = check_sell_setup(i, o, h, l, c, sw_win, tol)
      if sig:
        ep, raw_sl = sig
        raw_dist = raw_sl - ep
        if raw_dist >= sl_min:
          s_dist = min(sl_max, raw_dist)
          in_p, side = True, "SELL"
          entry_px = ep
          sl_px = ep + s_dist
          tp_px = ep - (s_dist * RR_MULT)
          sl_dist = s_dist

  active_txt = (
      f"{side} @ {round(entry_px, 1)} | SL {round(sl_px, 1)} | TP {round(tp_px, 1)}"
      if in_p
      else "None (Flat)"
  )
  last_bias = trend_map.get(m15_keys[-1])
  bias_txt = "BUY (15m > 200EMA)" if last_bias is True else ("SELL (15m < 200EMA)" if last_bias is False else "N/A")
  return pd.DataFrame(logs), bal, active_txt, bias_txt


if run_btn:
  df, src = load_btc_3m(int(days_opt))
  res_df, end_bal, active_pos, bias_lbl = run_btc_sim(
      df, int(swing_win), int(fib_tol), float(min_sl_pts), float(max_sl_pts), cap_start, qty_btc
  )
  st.caption(f"Mode: {mode} | Source: {src} | 15m Bias: {bias_lbl} | Active: {active_pos}")
  if res_df.empty:
    st.info(f"Aa window ma koi closed trade nathi. Active: {active_pos}")
  else:
    win_cnt = int((res_df["Pts"] > 0).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trades", len(res_df))
    c2.metric("Win Rate %", round(win_cnt / len(res_df) * 100, 1))
    c3.metric("Net Points", round(float(res_df["Pts"].sum()), 1))
    c4.metric("Final Balance ($)", round(end_bal, 2))
    st.subheader("BTC Trade Log (1:2.5 RR)")
    st.dataframe(res_df.tail(50), hide_index=True, use_container_width=True)
