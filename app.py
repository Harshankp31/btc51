from datetime import datetime, timezone
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="BTC Real Market Backtest", layout="wide")
st.title("BTC Real Data — 15m 200 EMA & 0.5 Fib + 3m Pattern (1:2.5 RR)")

EMA_LEN = 200
RR_MULT = 2.5

source_mode = st.selectbox(
    "Real Data Source",
    ["CryptoCompare (BTC/USD)", "Delta Exchange (BTCUSD)", "GitHub Raw CSV URL"],
)
raw_csv_url = st.text_input(
    "GitHub Raw CSV URL (if selected above)",
    value="",
    placeholder="https://raw.githubusercontent.com/<user>/<repo>/main/btc_3m.csv",
)
limit_bars = st.slider("Candles Limit", 500, 2000, 1500, step=250)
m15_fvg_win = st.slider("15m FVG / Swing Lookback", 6, 40, 20, step=2)
zone_buf_pct = st.slider("0.5 Fib Zone Buffer (%)", 0.05, 2.50, 0.75, step=0.05)
min_sl = st.number_input("Min SL (pts)", min_value=20.0, value=80.0, step=20.0)
max_sl = st.number_input("Max SL Cap (pts)", min_value=100.0, value=1500.0, step=50.0)
cap_start = st.number_input("Virtual Capital ($)", min_value=100.0, value=10000.0, step=500.0)
qty_btc = st.number_input("Qty (BTC)", min_value=0.001, value=0.1, step=0.01)
run_btn = st.button("Run Real BTC Backtest", type="primary")


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
  if df is None or df.empty:
    return pd.DataFrame(columns=["dt", "o", "h", "l", "c"])
  out = df.copy()
  out["dt"] = pd.to_datetime(out["dt"], errors="coerce", utc=True).dt.tz_convert(None)
  for col in ["o", "h", "l", "c"]:
    out[col] = pd.to_numeric(out[col], errors="coerce")
  out = out.dropna(subset=["dt", "o", "h", "l", "c"]).sort_values("dt").drop_duplicates("dt")
  if out.empty:
    return pd.DataFrame(columns=["dt", "o", "h", "l", "c"])
  m3 = (
      out.set_index("dt")
      .resample("3min")
      .agg({"o": "first", "h": "max", "l": "min", "c": "last"})
      .dropna()
      .reset_index()
  )
  return m3


@st.cache_data(ttl=180, show_spinner=False)
def fetch_cryptocompare_btc(n_limit: int):
  # histominute with aggregate=3 gives 3-minute real BTC/USD bars
  url = "https://min-api.cryptocompare.com/data/v2/histominute"
  params = {
      "fsym": "BTC",
      "tsym": "USD",
      "aggregate": 3,
      "limit": min(int(n_limit), 2000),
  }
  try:
    r = requests.get(url, params=params, timeout=10)
    if r.status_code != 200:
      return pd.DataFrame(), f"CryptoCompare HTTP {r.status_code}"
    js = r.json()
    arr = (((js or {}).get("Data") or {}).get("Data")) or []
    if not arr:
      return pd.DataFrame(), "CryptoCompare empty data"
    rows = [
        {
            "dt": pd.to_datetime(int(x["time"]), unit="s", utc=True),
            "o": x.get("open"),
            "h": x.get("high"),
            "l": x.get("low"),
            "c": x.get("close"),
        }
        for x in arr
    ]
    df = normalize_ohlc(pd.DataFrame(rows))
    if df.empty:
      return pd.DataFrame(), "CryptoCompare OHLC parse failed"
    return df, "CryptoCompare (BTC/USD 3m)"
  except Exception as exc:
    return pd.DataFrame(), f"CryptoCompare error: {exc}"


@st.cache_data(ttl=180, show_spinner=False)
def fetch_delta_btc(n_limit: int):
  now_sec = int(datetime.now(timezone.utc).timestamp())
  start_sec = now_sec - (int(n_limit) * 3 * 60)
  endpoints = [
      "https://api.india.delta.exchange/v2/history/candles",
      "https://api.delta.exchange/v2/history/candles",
  ]
  for base_url in endpoints:
    try:
      r = requests.get(
          base_url,
          params={
              "symbol": "BTCUSD",
              "resolution": "3m",
              "start": start_sec,
              "end": now_sec,
          },
          timeout=10,
      )
      if r.status_code != 200:
        continue
      js = r.json()
      arr = (js or {}).get("result") or []
      if not arr:
        continue
      rows = [
          {
              "dt": pd.to_datetime(int(x["time"]), unit="s", utc=True),
              "o": x.get("open"),
              "h": x.get("high"),
              "l": x.get("low"),
              "c": x.get("close"),
          }
          for x in arr
          if isinstance(x, dict) and "time" in x
      ]
      df = normalize_ohlc(pd.DataFrame(rows))
      if not df.empty:
        return df, f"Delta Exchange ({base_url.split('/')[2]} BTCUSD 3m)"
    except Exception:
      continue
  return pd.DataFrame(), "Delta Exchange candles unavailable"


@st.cache_data(ttl=180, show_spinner=False)
def fetch_github_csv(url_str: str):
  u = (url_str or "").strip()
  if not u:
    return pd.DataFrame(), "GitHub Raw CSV URL empty che."
  try:
    r = requests.get(u, timeout=12)
    if r.status_code != 200:
      return pd.DataFrame(), f"CSV download failed (HTTP {r.status_code})"
    from io import StringIO
    raw_df = pd.read_csv(StringIO(r.text))
    cols_low = {c.lower().strip(): c for c in raw_df.columns}
    t_col = next(
        (cols_low[c] for c in ["time", "datetime", "date", "timestamp", "dt"] if c in cols_low),
        None,
    )
    o_col = next((cols_low[c] for c in ["open", "o"] if c in cols_low), None)
    h_col = next((cols_low[c] for c in ["high", "h"] if c in cols_low), None)
    l_col = next((cols_low[c] for c in ["low", "l"] if c in cols_low), None)
    c_col = next((cols_low[c] for c in ["close", "c"] if c in cols_low), None)
    if not all([t_col, o_col, h_col, l_col, c_col]):
      return pd.DataFrame(), "CSV ma time, open, high, low, close columns nathi."

    ts_num = pd.to_numeric(raw_df[t_col], errors="coerce")
    if ts_num.notna().mean() > 0.8:
      unit = "ms" if float(ts_num.dropna().median()) > 1e11 else "s"
      dt_s = pd.to_datetime(ts_num, unit=unit, utc=True)
    else:
      dt_s = pd.to_datetime(raw_df[t_col], errors="coerce", utc=True)

    df = normalize_ohlc(
        pd.DataFrame({
            "dt": dt_s,
            "o": raw_df[o_col],
            "h": raw_df[h_col],
            "l": raw_df[l_col],
            "c": raw_df[c_col],
        })
    )
    if df.empty:
      return pd.DataFrame(), "CSV data parse thai shakyo nathi."
    return df, "GitHub Raw CSV"
  except Exception as exc:
    return pd.DataFrame(), f"CSV error: {exc}"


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


def run_real_backtest(df: pd.DataFrame, fvg_win: int, buf_pct: float, sl_min: float, sl_max: float, start_bal: float, qty: float):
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
  with st.spinner("Loading real BTC market data..."):
    if source_mode == "CryptoCompare (BTC/USD)":
      df, info_msg = fetch_cryptocompare_btc(int(limit_bars))
    elif source_mode == "Delta Exchange (BTCUSD)":
      df, info_msg = fetch_delta_btc(int(limit_bars))
    else:
      df, info_msg = fetch_github_csv(raw_csv_url)

  if df.empty:
    st.error(f"Real data load nathi thayo ({info_msg}). Bijo source try karo ke GitHub Raw CSV URL aapo.")
    st.stop()

  res, end_bal = run_real_backtest(
      df,
      int(m15_fvg_win),
      float(zone_buf_pct),
      float(min_sl),
      float(max_sl),
      float(cap_start),
      float(qty_btc),
  )
  st.caption(
      f"Real Source: {info_msg} | Bars: {len(df)} | {df['dt'].min().strftime('%Y-%m-%d %H:%M')} to {df['dt'].max().strftime('%Y-%m-%d %H:%M')}"
  )

  if res.empty:
    st.warning("Real data ma aa parameters par koi closed trade malya nathi. 0.5 Fib Zone Buffer (%) ke Lookback adjust kari juo.")
    st.stop()

  wins = int((res["Pts"] > 0).sum())
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Total Trades", len(res))
  c2.metric("Win Rate %", round(wins / len(res) * 100, 1))
  c3.metric("Net Points", round(float(res["Pts"].sum()), 1))
  c4.metric("Final Balance ($)", round(end_bal, 2))

  st.subheader("Real BTC Trade Log")
  st.dataframe(res.tail(50), hide_index=True, use_container_width=True)