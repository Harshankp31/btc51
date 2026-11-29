from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="BTC Backtest — Fees, Slippage & Session", layout="wide")
st.title("BTCUSDT — 15m FVG & 0.5 Fib + 3m Pattern (Partial TP + Fees/Slippage/Session)")

RR_1 = 1.0
RR_2 = 2.0
RR_3 = 2.5

years_opt = st.selectbox("Target History (Years)", [1, 2, 3, 5], index=3)
chunk_days = st.slider("Fetch Chunk Size (Days)", 7, 30, 15, step=1)
m15_fvg_win = st.slider("15m FVG / Swing Lookback", 6, 50, 25, step=1)
zone_buf_pct = st.slider("0.5 Fib Zone Buffer (%)", 0.10, 3.00, 1.00, step=0.05)

col_s1, col_s2, col_s3 = st.columns(3)
use_session = col_s1.checkbox("Enable UTC Session Filter", value=False)
start_hr_utc = col_s2.number_input("Start Hour (UTC)", min_value=0, max_value=23, value=12, step=1)
end_hr_utc = col_s3.number_input("End Hour (UTC)", min_value=0, max_value=23, value=21, step=1)

col_f1, col_f2, col_f3, col_f4 = st.columns(4)
fee_pct_side = col_f1.number_input("Fee % (Per Side)", min_value=0.0, max_value=1.0, value=0.05, step=0.01, format="%.3f")
slip_pts_side = col_f2.number_input("Slippage (pts / side)", min_value=0.0, max_value=200.0, value=5.0, step=1.0)
min_sl = col_f3.number_input("Min SL (pts)", min_value=10.0, value=60.0, step=10.0)
max_sl = col_f4.number_input("Max SL Cap (pts)", min_value=100.0, value=2000.0, step=50.0)

col_c1, col_c2, col_c3 = st.columns([1, 1, 1])
cap_start = col_c1.number_input("Virtual Capital ($)", min_value=100.0, value=10000.0, step=500.0)
qty_btc = col_c2.number_input("Total Qty (BTC)", min_value=0.004, value=0.1, step=0.01)
run_btn = col_c3.button("Fetch & Run Backtest", type="primary")


def is_in_session(hour_val: int, enabled: bool, s_hr: int, e_hr: int) -> bool:
  if not enabled:
    return True
  if s_hr == e_hr:
    return True
  if s_hr < e_hr:
    return s_hr <= hour_val < e_hr
  return (hour_val >= s_hr) or (hour_val < e_hr)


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

  ts_list = m15.index.tolist()
  h_arr = m15["h"].tolist()
  l_arr = m15["l"].tolist()

  setup_map = {}
  for j in range(max(4, fvg_win + 2), len(m15)):
    start_k = max(2, j - fvg_win)

    bull_fvg_idx = None
    for k in range(j - 1, start_k - 1, -1):
      if h_arr[k - 2] < l_arr[k]:
        bull_fvg_idx = k
        break

    bear_fvg_idx = None
    for k in range(j - 1, start_k - 1, -1):
      if l_arr[k - 2] > h_arr[k]:
        bear_fvg_idx = k
        break

    buy_setup = None
    if bull_fvg_idx is not None:
      sw_l = float(min(l_arr[max(0, bull_fvg_idx - 3) : bull_fvg_idx + 1]))
      sw_h = float(max(h_arr[bull_fvg_idx:j]))
      fib_05_buy = sw_l + 0.5 * (sw_h - sw_l)
      buy_setup = (fib_05_buy, sw_l)

    sell_setup = None
    if bear_fvg_idx is not None:
      sw_h = float(max(h_arr[max(0, bear_fvg_idx - 3) : bear_fvg_idx + 1]))
      sw_l = float(min(l_arr[bear_fvg_idx:j]))
      fib_05_sell = sw_h - 0.5 * (sw_h - sw_l)
      sell_setup = (fib_05_sell, sw_h)

    setup_map[pd.Timestamp(ts_list[j])] = (buy_setup, sell_setup)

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


def calc_streak_and_dd_days(logs_df: pd.DataFrame):
  if logs_df.empty:
    return 0, 0.0, 0.0

  cur_loss_streak = 0
  max_loss_streak = 0
  cur_streak_start = None
  max_streak_days = 0.0

  peak_pnl = 0.0
  peak_dt = None
  max_dd_days = 0.0

  for _, row in logs_df.iterrows():
    dt_val = row["_dt"]
    pnl_val = float(row["Net PnL ($)"])
    cum_pnl_val = float(row["Cum PnL ($)"])

    if pnl_val < 0:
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

    if peak_dt is None or cum_pnl_val >= peak_pnl:
      peak_pnl = cum_pnl_val
      peak_dt = dt_val
    else:
      d_days = (dt_val - peak_dt).total_seconds() / 86400.0
      if d_days > max_dd_days:
        max_dd_days = d_days

  return max_loss_streak, round(max_streak_days, 1), round(max_dd_days, 1)


def run_partial_backtest(
    df: pd.DataFrame,
    fvg_win: int,
    buf_pct: float,
    sl_min: float,
    sl_max: float,
    start_bal: float,
    qty: float,
    fee_pct: float,
    slip_pts: float,
    sess_enabled: bool,
    sess_start: int,
    sess_end: int,
):
  if df is None or len(df) < max(fvg_win * 5, 30):
    return pd.DataFrame(), float(start_bal), 0.0, 0.0, 0, 0.0, 0.0, 0.0

  setup_map = build_m15_setup_map(df, fvg_win)
  o = df["o"].tolist()
  h = df["h"].tolist()
  l = df["l"].tolist()
  c = df["c"].tolist()
  dt_list = df["dt"].tolist()
  dt_str = df["dt"].dt.strftime("%Y-%m-%d %H:%M").tolist()
  hr_list = df["dt"].dt.hour.tolist()
  m15_keys = df["dt"].dt.floor("15min").tolist()

  logs = []
  bal = float(start_bal)
  peak_bal = float(start_bal)
  max_dd_usd = 0.0

  cum_pnl = 0.0
  peak_pnl = 0.0
  max_dd_pnl = 0.0
  total_fees_paid = 0.0

  in_pos = False
  side = ""
  entry_px = 0.0
  exec_entry_px = 0.0
  sl_px = 0.0
  sl_dist = 0.0
  rem_qty = 0.0
  booked_1 = False
  booked_2 = False

  fee_rate = float(fee_pct) / 100.0
  slip_val = float(slip_pts)

  def record_leg(idx_i, leg_lbl, exit_px_raw, leg_qty):
    nonlocal bal, peak_bal, max_dd_usd, cum_pnl, peak_pnl, max_dd_pnl, total_fees_paid
    if leg_qty <= 0:
      return
    if side == "BUY":
      eff_exit = float(exit_px_raw) - slip_val
      raw_pts = eff_exit - exec_entry_px
    else:
      eff_exit = float(exit_px_raw) + slip_val
      raw_pts = exec_entry_px - eff_exit

    gross_pnl = raw_pts * leg_qty
    leg_fee = ((exec_entry_px * leg_qty) + (eff_exit * leg_qty)) * fee_rate
    net_leg_pnl = gross_pnl - leg_fee

    total_fees_paid += leg_fee
    bal += net_leg_pnl
    cum_pnl += net_leg_pnl

    if bal > peak_bal:
      peak_bal = bal
    dd_usd = peak_bal - bal
    if dd_usd > max_dd_usd:
      max_dd_usd = dd_usd

    if cum_pnl > peak_pnl:
      peak_pnl = cum_pnl
    dd_pnl = peak_pnl - cum_pnl
    if dd_pnl > max_dd_pnl:
      max_dd_pnl = dd_pnl

    logs.append({
        "_dt": dt_list[idx_i],
        "Time": dt_str[idx_i],
        "UTC_Hr": hr_list[idx_i],
        "Side": side,
        "Qty": round(leg_qty, 4),
        "Entry": round(exec_entry_px, 1),
        "SL": round(sl_px, 1),
        "Leg": leg_lbl,
        "Pts": round(raw_pts, 1),
        "Fee ($)": round(leg_fee, 2),
        "Net PnL ($)": round(net_leg_pnl, 2),
        "Cum PnL ($)": round(cum_pnl, 2),
        "DD ($)": round(dd_usd, 2),
        "Balance ($)": round(bal, 2),
    })

  for i in range(8, len(df)):
    if in_pos:
      if side == "BUY":
        tp1_px = entry_px + sl_dist * RR_1
        tp2_px = entry_px + sl_dist * RR_2
        tp3_px = entry_px + sl_dist * RR_3

        if l[i] <= sl_px and rem_qty > 0:
          record_leg(i, "SL", sl_px, rem_qty)
          rem_qty = 0.0
          in_pos = False
          continue

        if h[i] >= tp3_px and rem_qty > 0:
          if not booked_1:
            q1 = min(qty * 0.50, rem_qty)
            record_leg(i, "TP_1R_50%", tp1_px, q1)
            rem_qty -= q1
            booked_1 = True
          if not booked_2:
            q2 = min(qty * 0.25, rem_qty)
            record_leg(i, "TP_2R_25%", tp2_px, q2)
            rem_qty -= q2
            booked_2 = True
          if rem_qty > 0:
            record_leg(i, "TP_2.5R_25%", tp3_px, rem_qty)
            rem_qty = 0.0
          in_pos = False
          continue

        if (not booked_2) and h[i] >= tp2_px and rem_qty > 0:
          if not booked_1:
            q1 = min(qty * 0.50, rem_qty)
            record_leg(i, "TP_1R_50%", tp1_px, q1)
            rem_qty -= q1
            booked_1 = True
          q2 = min(qty * 0.25, rem_qty)
          record_leg(i, "TP_2R_25%", tp2_px, q2)
          rem_qty -= q2
          booked_2 = True

        if (not booked_1) and h[i] >= tp1_px and rem_qty > 0:
          q1 = min(qty * 0.50, rem_qty)
          record_leg(i, "TP_1R_50%", tp1_px, q1)
          rem_qty -= q1
          booked_1 = True

      else:
        tp1_px = entry_px - sl_dist * RR_1
        tp2_px = entry_px - sl_dist * RR_2
        tp3_px = entry_px - sl_dist * RR_3

        if h[i] >= sl_px and rem_qty > 0:
          record_leg(i, "SL", sl_px, rem_qty)
          rem_qty = 0.0
          in_pos = False
          continue

        if l[i] <= tp3_px and rem_qty > 0:
          if not booked_1:
            q1 = min(qty * 0.50, rem_qty)
            record_leg(i, "TP_1R_50%", tp1_px, q1)
            rem_qty -= q1
            booked_1 = True
          if not booked_2:
            q2 = min(qty * 0.25, rem_qty)
            record_leg(i, "TP_2R_25%", tp2_px, q2)
            rem_qty -= q2
            booked_2 = True
          if rem_qty > 0:
            record_leg(i, "TP_2.5R_25%", tp3_px, rem_qty)
            rem_qty = 0.0
          in_pos = False
          continue

        if (not booked_2) and l[i] <= tp2_px and rem_qty > 0:
          if not booked_1:
            q1 = min(qty * 0.50, rem_qty)
            record_leg(i, "TP_1R_50%", tp1_px, q1)
            rem_qty -= q1
            booked_1 = True
          q2 = min(qty * 0.25, rem_qty)
          record_leg(i, "TP_2R_25%", tp2_px, q2)
          rem_qty -= q2
          booked_2 = True

        if (not booked_1) and l[i] <= tp1_px and rem_qty > 0:
          q1 = min(qty * 0.50, rem_qty)
          record_leg(i, "TP_1R_50%", tp1_px, q1)
          rem_qty -= q1
          booked_1 = True

      continue

    if not is_in_session(int(hr_list[i]), sess_enabled, int(sess_start), int(sess_end)):
      continue

    pair = setup_map.get(m15_keys[i])
    if pair is None:
      continue
    buy_setup, sell_setup = pair

    opened = False
    if buy_setup is not None:
      fib_05_b, sw_l_b = buy_setup
      sig = check_buy_3m(i, o, h, l, c, fib_05_b, sw_l_b, buf_pct)
      if sig is not None:
        ep, raw_sl = sig
        raw_d = ep - raw_sl
        if raw_d >= sl_min:
          d_use = min(sl_max, raw_d)
          in_pos, side, opened = True, "BUY", True
          entry_px = ep
          exec_entry_px = ep + slip_val
          sl_px = ep - d_use
          sl_dist = d_use
          rem_qty = float(qty)
          booked_1 = False
          booked_2 = False

    if (not opened) and (sell_setup is not None):
      fib_05_s, sw_h_s = sell_setup
      sig = check_sell_3m(i, o, h, l, c, fib_05_s, sw_h_s, buf_pct)
      if sig is not None:
        ep, raw_sl = sig
        raw_d = raw_sl - ep
        if raw_d >= sl_min:
          d_use = min(sl_max, raw_d)
          in_pos, side = True, "SELL"
          entry_px = ep
          exec_entry_px = ep - slip_val
          sl_px = ep + d_use
          sl_dist = d_use
          rem_qty = float(qty)
          booked_1 = False
          booked_2 = False

  out_df = pd.DataFrame(logs)
  max_ls, max_ls_days, max_dd_days = calc_streak_and_dd_days(out_df)
  return out_df, bal, max_dd_pnl, max_dd_usd, max_ls, max_ls_days, max_dd_days, total_fees_paid


if run_btn:
  with st.spinner("Fetching multi-chunk Delta 3m history..."):
    df, info_msg = fetch_delta_multi_year(int(years_opt), int(chunk_days))

  if df.empty:
    st.error(f"Data load nathi thayo: {info_msg}")
    st.stop()

  (
      res,
      end_bal,
      max_dd_pnl,
      max_dd_usd,
      max_ls,
      max_ls_days,
      max_dd_days,
      total_fees_paid,
  ) = run_partial_backtest(
      df,
      int(m15_fvg_win),
      float(zone_buf_pct),
      float(min_sl),
      float(max_sl),
      float(cap_start),
      float(qty_btc),
      float(fee_pct_side),
      float(slip_pts_side),
      bool(use_session),
      int(start_hr_utc),
      int(end_hr_utc),
  )
  st.caption(
      f"{info_msg} | From {df['dt'].min().strftime('%Y-%m-%d %H:%M')} to {df['dt'].max().strftime('%Y-%m-%d %H:%M')} | 3m Bars: {len(df)}"
  )

  if res.empty:
    st.warning("Aa data ma koi closed trade leg malya nathi.")
    st.stop()

  wins = int((res["Net PnL ($)"] > 0).sum())
  c1, c2, c3, c4, c5 = st.columns(5)
  c1.metric("Total Legs", len(res))
  c2.metric("Win Legs %", round(wins / len(res) * 100, 1))
  c3.metric("Net PnL ($)", round(float(res["Net PnL ($)"].sum()), 2))
  c4.metric("Final Balance ($)", round(end_bal, 2))
  c5.metric("Max Drawdown ($)", round(max_dd_usd, 2))

  d1, d2, d3, d4 = st.columns(4)
  d1.metric("Max Loss Streak (Legs)", max_ls)
  d2.metric("Max Loss Streak (Days)", max_ls_days)
  d3.metric("Max DD Duration (Days)", max_dd_days)
  d4.metric("Total Fees ($)", round(total_fees_paid, 2))

  st.subheader("Cumulative PnL Curve ($)")
  st.line_chart(res.set_index("Time")["Cum PnL ($)"])

  st.subheader("Partial Booking Trade Log")
  st.dataframe(res.drop(columns=["_dt"]).tail(60), hide_index=True, use_container_width=True)