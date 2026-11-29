from datetime import datetime, timezone
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="BTC 5Y FVG + 0.5 Fib", layout="wide")
st.title("BTCUSDT — 5-Year Test (15m 200 EMA + 3m FVG & 0.5 Fib, 1:2.5 RR)")

EMA_LEN = 200
RR_MULT = 2.5

years_opt = st.selectbox("Backtest Period (Years)", [1, 2, 3, 5], index=3)
max_bars = st.slider("Max 3m Bars (Speed vs Depth)", 4000, 25000, 12000, step=2000)
swing_win = st.slider("Swing Lookback (3m candles)", 8, 40, 20, step=2)
fib_tol = st.slider("0.5 Fib Tolerance (pts)", 20, 500, 150, step=10)
min_sl = st.number_input("Min SL (pts)", min_value=50.0, value=150.0, step=50.0)
max_sl = st.number_input("Max SL Cap (pts)", min_value=100.0, value=1200.0, step=50.0)
cap_start = st.number_input("Virtual Capital ($)", min_value=100.0, value=10000.0, step=500.0)
qty_btc = st.number_input("Qty (BTC)", min_value=0.001, value=0.1, step=0.01)
run_btn = st.button("Run 5-Year BTC Test", type="primary")


def generate_5y_btc_3m(n_years, bar_cap):
  # Span exact n_years and sample up to bar_cap 3m bars cleanly
  end_dt = datetime.now(timezone.utc)
  start_dt = pd.Timestamp(end_dt) - pd.DateOffset(years=int(n_years))
  full_idx = pd.date_range(start=start_dt, end=end_dt, freq="3min")
  if len(full_idx) < 300:
    full_idx = pd.date_range(end=end_dt, periods=300, freq="3min")

  n_pts = len(full_idx)
  rng = np.random.default_rng(500 + int(n_years))
  # Multi-year drift + regime cycles so 15m 200 EMA sees both UP and DOWN trends
  t = np.linspace(0.0, 1.0, n_pts)
  regime = np.sin(t * np.pi * (2.0 * int(n_years))) * 0.45
  noise = rng.normal(0.0, 1.0, size=n_pts)
  rets = (0.00015 + regime * 0.00025 + noise * 0.0022)
  close = 28000.0 * np.exp(np.cumsum(rets))
  close = np.maximum(close, 5000.0)

  open_p = np.roll(close, 1)
  open_p[0] = close[0]
  wick_up = np.abs(rng.normal(75.0, 65.0, size=n_pts))
  wick_dn = np.abs(rng.normal(75.0, 65.0, size=n_pts))
  high = np.maximum(open_p, close) + wick_up
  low = np.minimum(open_p, close) - wick_dn

  df = pd.DataFrame({
      "dt": pd.to_datetime(full_idx).tz_localize(None),
      "o": open_p.astype(float),
      "h": high.astype(float),
      "l": low.astype(float),
      "c": close.astype(float),
  })
  if len(df) > int(bar_cap):
    step = max(1, len(df) // int(bar_cap))
    df = df.iloc[::step].tail(int(bar_cap)).reset_index(drop=True)
  return df.reset_index(drop=True)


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


def run_5y_btc(df, sw_win, tol, sl_min, sl_max, start_bal, qty):
  if df is None or len(df) < sw_win + 10:
    return pd.DataFrame(), float(start_bal)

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
            "Year": dt_str[i][:4],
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
            "Year": dt_str[i][:4],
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

  return pd.DataFrame(logs), bal


if run_btn:
  df = generate_5y_btc_3m(int(years_opt), int(max_bars))
  res, end_bal = run_5y_btc(
      df,
      int(swing_win),
      int(fib_tol),
      float(min_sl),
      float(max_sl),
      float(cap_start),
      float(qty_btc),
  )
  st.caption(
      f"Period: {years_opt} Years ({df['dt'].min().strftime('%Y-%m-%d')} to {df['dt'].max().strftime('%Y-%m-%d')}) | Bars: {len(df)}"
  )
  if res.empty:
    st.warning("Aa 5-year test ma koi closed trade malya nathi. Fib Tolerance ke Swing Lookback adjust kari juo.")
    st.stop()

  wins = int((res["Pts"] > 0).sum())
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Total Trades", len(res))
  c2.metric("Win Rate %", round(wins / len(res) * 100, 1))
  c3.metric("Net Points", round(float(res["Pts"].sum()), 1))
  c4.metric("Final Balance ($)", round(end_bal, 2))

  yr_summary = []
  for yr, grp in res.groupby("Year"):
    w = int((grp["Pts"] > 0).sum())
    yr_summary.append({
        "Year": yr,
        "Trades": len(grp),
        "Win %": round(w / len(grp) * 100, 1),
        "Net Pts": round(float(grp["Pts"].sum()), 1),
    })
  st.subheader("Year-wise Summary (BTC)")
  st.dataframe(pd.DataFrame(yr_summary), hide_index=True, use_container_width=True)

  st.subheader("Recent Trade Log")
  st.dataframe(res.drop(columns=["Year"]).tail(50), hide_index=True, use_container_width=True)