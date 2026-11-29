from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="BTC Backtest — Loss Streak & DD Days", layout="wide")
st.title("BTCUSDT — 15m 200 EMA & 0.5 Fib + 3m Pattern (1:2.5 RR)")

EMA_LEN = 200
RR_MULT = 2.5

years_opt = st.selectbox("Target History (Years)", [1, 2, 3, 5], index=3)
chunk_days = st.slider("Fetch Chunk Size (Days)", 7, 30, 15, step=1)
m15_fvg_win = st.slider("15m FVG / Swing Lookback", 6, 50, 25, step=1)
zone_buf_pct = st.slider("0.5 Fib Zone Buffer (%)", 0.10, 3.00, 1.00, step=0.05)
min_sl = st.number_input("Min SL (pts)", min_value=10.0, value=60.0, step=10.0)
max_sl = st.number_input("Max SL Cap (pts)", min_value=100.0, value=2000.0, step=50.0)
cap_start = st.number_input("Virtual Capital ($)", min_value=100.0, value=10000.0, step=500.0)
qty_btc = st.number_input("Qty (BTC)", min_value=0.001, value=0.1, step=0.01)
run_btn = st.button("Fetch & Run Backtest", type="primary")


def normalize_3m(rows):
  if not rows:
    return pd.DataFrame(columns=["dt", "o", "h", "l", "c"])
  raw = pd.DataFrame(rows)
  raw["dt"] = pd.to_datetime(raw["dt"], errors="coerce", utc=True).dt.tz_convert(None)
  for col in ["o", "h", "l", "c"]:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")
  raw = raw.dropna(subset=["dt", "o", "h", "l", "c"]).sort_values("dt").drop_duplicates("dt")
  if raw.empty:
    return pd.DataFrame(columns=["dt", "o", "h", "l", "c"])
  return (
      raw.set_index("dt")
      .resample("3min")
      .agg({"o": "first", "h": "max", "l": "min", "c": "last"})
      .dropna()
      .reset_index()
  )


@st.cache_data(ttl=300, show_spinner=False)
def fetch_delta_multi_year(n_years: int, step_days: int):
  end_dt = datetime.now(timezone.utc)
  start_dt = end_dt - timedelta(days=int(n_years) * 365)
  endpoints = [
      "https://api.india.delta.exchange/v2/history/candles",
      "https://api.delta.exchange/v2/history/candles",
  ]
  active_url = None
  for u in endpoints:
    try:
      probe = requests.get(
          u,
          params={
              "symbol": "BTCUSD",
              "resolution": "3m",
              "start": int((end_dt - timedelta(days=2)).timestamp()),
              "end": int(end_dt.timestamp()),
          },
          timeout=10,
      )
      if probe.status_code == 200 and ((probe.json() or {}).get("result") or []):
        active_url = u
        break
    except Exception:
      continue

  if active_url is None:
    return pd.DataFrame(columns=["dt", "o", "h", "l", "c"]), "Delta endpoint reachable nathi"

  all_rows = []
  cur_end = end_dt
  max_chunks = (int(n_years) * 365 // max(1, int(step_days))) + 2
  empty_streak = 0

  for _ in range(max_chunks):
    if cur_end <= start_dt:
      break
    cur_start = max(start_dt, cur_end - timedelta(days=int(step_days)))
    try:
      r = requests.get(
          active_url,
          params={
              "symbol": "BTCUSD",
              "resolution": "3m",
              "start": int(cur_start.timestamp()),
              "end": int(cur_end.timestamp()),
          },
          timeout=10,
      )
      arr = ((r.json() or {}).get("result") or []) if r.status_code == 200 else []
    except Exception:
      arr = []

    if not arr:
      empty_streak += 1
      if empty_streak >= 3:
        break
    else:
      empty_streak = 0
      for x in arr:
        if isinstance(x, dict) and "time" in x:
          all_rows.append({
              "dt": pd.to_datetime(int(x["time"]), unit="s", utc=True),
              "o": x.get("open"),
              "h": x.get("high"),
              "l": x.get("low"),
              "c": x.get("close"),
          })
    cur_end = cur_start

  df = normalize_3m(all_rows)
  if df.empty:
    return df, "No 3m candles returned"
  span_days = (df["dt"].max() - df["dt"].min()).total_seconds() / 86400.0
  return df, f"Delta ({active_url.split('/')[2]}) | Actual Span: {span_days:.1f} days"


def build_m15_setup_map(df: pd.DataFrame, fvg_win: int):
  m15 = (
      df.set_index("dt")
      .resample("15min")
      .agg({"o": "first", "h": "max", "l": "min", "c": "last"})
      .dropna()
  )
  m15["ema200"] = m15["c"].ewm(span=EMA_LEN, adjust=False).mean()
  m15["up_bias"] = (m15["c"] > m15["ema200"]).shift(1)
  m15["ema_ref"] = m15["ema200"].shift(1)

  latest_ema = float(m15["ema200"].iloc[-1]) if len(m15) > 0 else 0.0
  latest_close = float(m15["c"].iloc[-1]) if len(m15) > 0 else 0.0
  latest_bias = "BULLISH" if latest_close > latest_ema else "BEARISH"

  ts_list = m15.index.tolist()
  h_arr = m15["h"].tolist()
  l_arr = m15["l"].tolist()
  up_arr = m15["up_bias"].tolist()
  ema_arr = m15["ema_ref"].tolist()

  setup_map = {}
  for j in range(max(4, fvg_win + 2), len(m15)):
    b_val = up_arr[j]
    ema_val = ema_arr[j]
    if pd.isna(b_val) or pd.isna(ema_val):
      continue
    up_f = bool(b_val)
    ema_f = float(ema_val)
    start_k = max(2, j - fvg_win)

    if up_f:
      fvg_idx = None
      for k in range(j - 1, start_k - 1, -1):
        if h_arr[k - 2] < l_arr[k]:
          fvg_idx = k
          break
      if fvg_idx is None:
        setup_map[pd.Timestamp(ts_list[j])] = (True, False, 0.0, 0.0, ema_f)
      else:
        sw_l = float(min(l_arr[max(0, fvg_idx - 3) : fvg_idx + 1]))
        sw_h = float(max(h_arr[fvg_idx:j]))
        fib_05 = sw_l + 0.5 * (sw_h - sw_l)
        setup_map[pd.Timestamp(ts_list[j])] = (True, True, fib_05, sw_l, ema_f)
    else:
      fvg_idx = None
      for k in range(j - 1, start_k - 1, -1):
        if l_arr[k - 2] > h_arr[k]:
          fvg_idx = k
          break
      if fvg_idx is None:
        setup_map[pd.Timestamp(ts_list[j])] = (False, False, 0.0, 0.0, ema_f)
      else:
        sw_h = float(max(h_arr[max(0, fvg_idx - 3) : fvg_idx + 1]))
        sw_l = float(min(l_arr[fvg_idx:j]))
        fib_05 = sw_h - 0.5 * (sw_h - sw_l)
        setup_map[pd.Timestamp(ts_list[j])] = (False, True, fib_05, sw_h, ema_f)

  return setup_map, latest_ema, latest_close, latest_bias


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


def calc_streak_and_dd_days(logs_df: pd.DataFrame):
  if logs_df.empty:
    return 0, 0.0, 0.0

  cur_loss_streak = 0
  max_loss_streak = 0
  cur_streak_start = None
  max_streak_days = 0.0

  peak_pts = 0.0
  peak_dt = None
  max_dd_days = 0.0

  for _, row in logs_df.iterrows():
    dt_val = row["_dt"]
    pts_val = float(row["Pts"])
    cum_pts = float(row["Cum Pts"])

    if pts_val < 0:
      if cur_loss_streak == 0:
        cur_streak_start = dt_val
      cur_loss_streak += 1
      if cur_loss_streak > max_loss_streak:
        max_loss_streak = cur_loss_streak
      if cur_streak_start is not None:
        s_days = (dt_val - cur_streak_start).total_seconds() / 86400.0
        if s_days > max_streak_days:
          max_streak_days = s_days
    else:
      cur_loss_streak = 0
      cur_streak_start = None

    if peak_dt is None or cum_pts >= peak_pts:
      peak_pts = cum_pts
      peak_dt = dt_val
    else:
      d_days = (dt_val - peak_dt).total_seconds() / 86400.0
      if d_days > max_dd_days:
        max_dd_days = d_days

  return max_loss_streak, round(max_streak_days, 1), round(max_dd_days, 1)


def run_backtest(df: pd.DataFrame, fvg_win: int, buf_pct: float, sl_min: float, sl_max: float, start_bal: float, qty: float):
  if df is None or len(df) < max(fvg_win * 5, 30):
    return pd.DataFrame(), float(start_bal), 0.0, 0.0, 0.0, 0.0, "N/A", 0, 0.0, 0.0

  setup_map, latest_ema, latest_close, latest_bias = build_m15_setup_map(df, fvg_win)
  o = df["o"].tolist()
  h = df["h"].tolist()
  l = df["l"].tolist()
  c = df["c"].tolist()
  dt_list = df["dt"].tolist()
  dt_str = df["dt"].dt.strftime("%Y-%m-%d %H:%M").tolist()
  m15_keys = df["dt"].dt.floor("15min").tolist()

  logs = []
  bal = float(start_bal)
  peak_bal = float(start_bal)
  max_dd_usd = 0.0

  cum_pts = 0.0
  peak_pts = 0.0
  max_dd_pts = 0.0

  in_pos = False
  side = ""
  entry_px = 0.0
  sl_px = 0.0
  tp_px = 0.0
  sl_dist = 0.0
  trade_ema = 0.0

  def record_close(idx_i, res_lbl, pts_val):
    nonlocal bal, peak_bal, max_dd_usd, cum_pts, peak_pts, max_dd_pts
    pnl = pts_val * qty
    bal += pnl
    cum_pts += pts_val

    if bal > peak_bal:
      peak_bal = bal
    dd_usd = peak_bal - bal
    if dd_usd > max_dd_usd:
      max_dd_usd = dd_usd

    if cum_pts > peak_pts:
      peak_pts = cum_pts
    dd_pts = peak_pts - cum_pts
    if dd_pts > max_dd_pts:
      max_dd_pts = dd_pts

    logs.append({
        "_dt": dt_list[idx_i],
        "Time": dt_str[idx_i],
        "Year": dt_str[idx_i][:4],
        "Side": side,
        "EMA 200": round(trade_ema, 1),
        "Entry": round(entry_px, 1),
        "SL": round(sl_px, 1),
        "TP": round(tp_px, 1),
        "Result": res_lbl,
        "Pts": round(pts_val, 1),
        "Cum Pts": round(cum_pts, 1),
        "DD Pts": round(dd_pts, 1),
        "PnL ($)": round(pnl, 2),
        "Balance ($)": round(bal, 2),
        "DD ($)": round(dd_usd, 2),
    })

  for i in range(8, len(df)):
    if in_pos:
      hit_sl = (l[i] <= sl_px) if side == "BUY" else (h[i] >= sl_px)
      hit_tp = (h[i] >= tp_px) if side == "BUY" else (l[i] <= tp_px)
      if hit_sl:
        record_close(i, "SL", -sl_dist)
        in_pos = False
      elif hit_tp:
        record_close(i, "TP_2.5R", sl_dist * RR_MULT)
        in_pos = False
      continue

    info = setup_map.get(m15_keys[i])
    if info is None:
      continue
    up_bias, has_fvg, fib_05, sw_ref, ema_val = info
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
          trade_ema = ema_val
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
          trade_ema = ema_val

  out_df = pd.DataFrame(logs)
  max_ls, max_ls_days, max_dd_days = calc_streak_and_dd_days(out_df)
  return (
      out_df,
      bal,
      max_dd_pts,
      max_dd_usd,
      latest_ema,
      latest_close,
      latest_bias,
      max_ls,
      max_ls_days,
      max_dd_days,
  )


if run_btn:
  with st.spinner("Fetching multi-chunk Delta 3m history..."):
    df, info_msg = fetch_delta_multi_year(int(years_opt), int(chunk_days))

  if df.empty:
    st.error(f"Data load nathi thayo: {info_msg}")
    st.stop()

  (
      res,
      end_bal,
      max_dd_pts,
      max_dd_usd,
      latest_ema,
      latest_close,
      latest_bias,
      max_ls,
      max_ls_days,
      max_dd_days,
  ) = run_backtest(
      df,
      int(m15_fvg_win),
      float(zone_buf_pct),
      float(min_sl),
      float(max_sl),
      float(cap_start),
      float(qty_btc),
  )
  st.caption(
      f"{info_msg} | From {df['dt'].min().strftime('%Y-%m-%d %H:%M')} to {df['dt'].max().strftime('%Y-%m-%d %H:%M')} | 3m Bars: {len(df)}"
  )

  m1, m2, m3 = st.columns(3)
  m1.metric("15m EMA 200", round(latest_ema, 1))
  m2.metric("Max Loss Streak (Trades)", max_ls)
  m3.metric("Max Loss Streak (Days)", max_ls_days)

  if res.empty:
    st.warning("Aa data ma koi closed trade malya nathi.")
    st.stop()

  wins = int((res["Pts"] > 0).sum())
  c1, c2, c3, c4, c5 = st.columns(5)
  c1.metric("Total Trades", len(res))
  c2.metric("Win Rate %", round(wins / len(res) * 100, 1))
  c3.metric("Net Points", round(float(res["Pts"].sum()), 1))
  c4.metric("Max Drawdown (Pts)", round(max_dd_pts, 1))
  c5.metric("Max DD Duration (Days)", max_dd_days)

  st.subheader("Cumulative Points Curve")
  st.line_chart(res.set_index("Time")["Cum Pts"])

  st.subheader("Recent Trade Log")
  st.dataframe(res.drop(columns=["_dt", "Year"]).tail(50), hide_index=True, use_container_width=True)