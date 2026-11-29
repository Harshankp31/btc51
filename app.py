from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="BTC Bybit Real Data Backtest", layout="wide")
st.title("BTCUSDT (Bybit Real Data) — 15m 200 EMA & 0.5 Fib + 3m Pattern (1:2.5 RR)")

EMA_LEN = 200
RR_MULT = 2.5

days_opt = st.selectbox("Real History Window (Days)", [3, 7, 14, 30], index=2)
m15_fvg_win = st.slider("15m FVG / Swing Lookback", 6, 40, 20, step=2)
zone_buf_pct = st.slider("0.5 Fib Zone Buffer (%)", 0.05, 2.00, 0.50, step=0.05)
min_sl = st.number_input("Min SL (pts)", min_value=20.0, value=100.0, step=20.0)
max_sl = st.number_input("Max SL Cap (pts)", min_value=100.0, value=1500.0, step=50.0)
cap_start = st.number_input("Virtual Capital ($)", min_value=100.0, value=10000.0, step=500.0)
qty_btc = st.number_input("Qty (BTC)", min_value=0.001, value=0.1, step=0.01)
run_btn = st.button("Run Bybit BTC Test", type="primary")


@st.cache_data(ttl=300, show_spinner=False)
def fetch_bybit_btc_3m(n_days: int):
  end_dt = datetime.now(timezone.utc)
  start_dt = end_dt - timedelta(days=int(n_days))
  start_ms = int(start_dt.timestamp() * 1000)
  end_ms = int(end_dt.timestamp() * 1000)
  step_ms = 3 * 60 * 1000

  url = "https://api.bybit.com/v5/market/kline"
  rows = []
  cur_ms = start_ms

  # Paginate up to 20 chunks (~20,000 3m bars)
  for _ in range(20):
    if cur_ms >= end_ms:
      break
    params = {
        "category": "linear",
        "symbol": "BTCUSDT",
        "interval": "3",
        "start": cur_ms,
        "end": end_ms,
        "limit": 1000,
    }
    try:
      resp = requests.get(url, params=params, timeout=10)
    except Exception:
      break
    if resp.status_code != 200:
      break
    payload = resp.json() if resp.text else {}
    result = payload.get("result") if isinstance(payload, dict) else {}
    candle_list = result.get("list") if isinstance(result, dict) else []
    if not isinstance(candle_list, list) or not candle_list:
      break

    # Bybit returns reverse chronological order; sort ascending by startTime
    candle_list_sorted = sorted(candle_list, key=lambda x: int(x[0]))
    for item in candle_list_sorted:
      if len(item) >= 5:
        rows.append([item[0], item[1], item[2], item[3], item[4]])

    last_ms = int(candle_list_sorted[-1][0])
    next_ms = last_ms + step_ms
    if next_ms <= cur_ms:
      break
    cur_ms = next_ms
    if len(candle_list_sorted) < 1000:
      break

  if not rows:
    return pd.DataFrame(columns=["dt", "o", "h", "l", "c"])

  raw = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c"])
  raw["dt"] = (
      pd.to_datetime(pd.to_numeric(raw["t"], errors="coerce"), unit="ms", utc=True)
      .dt.tz_convert(None)
  )
  for col in ["o", "h", "l", "c"]:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")
  raw = raw.dropna(subset=["dt", "o", "h", "l", "c"]).sort_values("dt").drop_duplicates("dt")

  m3 = (
      raw.set_index("dt")
      .resample("3min")
      .agg({"o": "first", "h": "max", "l": "min", "c": "last"})
      .dropna()
      .reset_index()
  )
  return m3


def build_m15_setup_map(df: pd.DataFrame, fvg_win: int):
  m15 = (
      df.set_index("dt")
      .resample("15min")
      .agg({"o": "first", "h": "max", "l": "min", "c": "last"})
      .dropna()
  )
  m15["ema200"] = m15["c"].ewm(span=EMA_LEN, adjust=False).mean()
  m15["up_bias"] = (m15["c"] > m15["ema200"]).shift(1)

  ts_list = m15.index.tolist()
  h_arr = m15["h"].tolist()
  l_arr = m15["l"].tolist()
  up_arr = m15["up_bias"].tolist()

  setup_map = {}
  for j in range(max(4, fvg_win + 2), len(m15)):
    b_val = up_arr[j]
    if pd.isna(b_val):
      continue
    up_f = bool(b_val)
    start_k = max(2, j - fvg_win)

    if up_f:
      fvg_idx = None
      for k in range(j - 1, start_k - 1, -1):
        if h_arr[k - 2] < l_arr[k]:
          fvg_idx = k
          break
      if fvg_idx is None:
        setup_map[pd.Timestamp(ts_list[j])] = (True, False, 0.0, 0.0)
      else:
        sw_l = float(min(l_arr[max(0, fvg_idx - 3) : fvg_idx + 1]))
        sw_h = float(max(h_arr[fvg_idx:j]))
        fib_05 = sw_l + 0.5 * (sw_h - sw_l)
        setup_map[pd.Timestamp(ts_list[j])] = (True, True, fib_05, sw_l)
    else:
      fvg_idx = None
      for k in range(j - 1, start_k - 1, -1):
        if l_arr[k - 2] > h_arr[k]:
          fvg_idx = k
          break
      if fvg_idx is None:
        setup_map[pd.Timestamp(ts_list[j])] = (False, False, 0.0, 0.0)
      else:
        sw_h = float(max(h_arr[max(0, fvg_idx - 3) : fvg_idx + 1]))
        sw_l = float(min(l_arr[fvg_idx:j]))
        fib_05 = sw_h - 0.5 * (sw_h - sw_l)
        setup_map[pd.Timestamp(ts_list[j])] = (False, True, fib_05, sw_h)

  return setup_map


def check_buy_3m(i, o, h, l, c, fib_05, sw_l, buf_pct):
  if i < 6 or fib_05 <= 0:
    return None
  g_idx, r1, r2, r3 = i - 4, i - 3, i - 2, i - 1
  if not (c[g_idx] > o[g_idx] and c[r1] < o[r1] and c[r2] < o[r2] and c[r3] < o[r3]):
    return None
  tol = fib_05 * (buf_pct / 100.0)
  win_low = float(min(l[g_idx : i + 1]))
  win_high = float(max(h[g_idx : i + 1]))
  in_05_zone = (win_low <= fib_05 + tol) and (win_high >= fib_05 - tol)
  if in_05_zone and h[i] > h[g_idx]:
    sl_ref = min(sw_l, float(min(l[g_idx:i])))
    return float(h[g_idx]), float(sl_ref)
  return None


def check_sell_3m(i, o, h, l, c, fib_05, sw_h, buf_pct):
  if i < 6 or fib_05 <= 0:
    return None
  r_idx, g1, g2, g3 = i - 4, i - 3, i - 2, i - 1
  if not (c[r_idx] < o[r_idx] and c[g1] > o[g1] and c[g2] > o[g2] and c[g3] > o[g3]):
    return None
  tol = fib_05 * (buf_pct / 100.0)
  win_low = float(min(l[r_idx : i + 1]))
  win_high = float(max(h[r_idx : i + 1]))
  in_05_zone = (win_low <= fib_05 + tol) and (win_high >= fib_05 - tol)
  if in_05_zone and l[i] < l[r_idx]:
    sl_ref = max(sw_h, float(max(h[r_idx:i])))
    return float(l[r_idx]), float(sl_ref)
  return None


def run_bybit_btc(df: pd.DataFrame, fvg_win: int, buf_pct: float, sl_min: float, sl_max: float, start_bal: float, qty: float):
  if df is None or len(df) < max(fvg_win * 5, 30):
    return pd.DataFrame(), float(start_bal)

  setup_map = build_m15_setup_map(df, fvg_win)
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

  for i in range(8, len(df)):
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

    info = setup_map.get(m15_keys[i])
    if info is None:
      continue
    up_bias, has_fvg, fib_05, sw_ref = info
    if not has_fvg:
      continue

    if up_bias:
      sig = check_buy_3m(i, o, h, l, c, fib_05, sw_ref, buf_pct)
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
      sig = check_sell_3m(i, o, h, l, c, fib_05, sw_ref, buf_pct)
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
  with st.spinner("Fetching real BTCUSDT 3m data from Bybit..."):
    df = fetch_bybit_btc_3m(int(days_opt))

  if df.empty:
    st.error("Bybit par thi pan real data load thai shakyo nathi (cloud network block hoi shake che).")
    st.stop()

  res, end_bal = run_bybit_btc(
      df,
      int(m15_fvg_win),
      float(zone_buf_pct),
      float(min_sl),
      float(max_sl),
      float(cap_start),
      float(qty_btc),
  )
  st.caption(
      f"Source: Bybit Linear BTCUSDT 3m | Range: {df['dt'].min().strftime('%Y-%m-%d %H:%M')} to {df['dt'].max().strftime('%Y-%m-%d %H:%M')} | Bars: {len(df)}"
  )

  if res.empty:
    st.warning("Bybit data ma aa parameters par koi closed trade malya nathi. 0.5 Fib Zone Buffer (%) ke Lookback badli juo.")
    st.stop()

  wins = int((res["Pts"] > 0).sum())
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Total Trades", len(res))
  c2.metric("Win Rate %", round(wins / len(res) * 100, 1))
  c3.metric("Net Points", round(float(res["Pts"].sum()), 1))
  c4.metric("Final Balance ($)", round(end_bal, 2))

  st.subheader("Bybit BTC Trade Log")
  st.dataframe(res.tail(50), hide_index=True, use_container_width=True)