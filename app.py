import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Signal", page_icon="📈")

# mode: (period, interval, fast, slow, ATR multiplier)
MODES = {"Intraday": ("1mo", "5m", 9, 21, 1.5),
         "Swing": ("5y", "1d", 20, 50, 2.0),
         "Long Term": ("10y", "1wk", 10, 40, 3.0)}
TOP = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
       "SBIN", "ITC", "LT", "BHARTIARTL", "HINDUNILVR"]

@st.cache_data(ttl=60, show_spinner=False)
def load(sym, period, interval):
    d = yf.download(sym + ".NS", period=period, interval=interval,
                    auto_adjust=True, multi_level_index=False, progress=False)
    if d.empty:
        return d
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    if d.index.tz is not None:
        d.index = d.index.tz_convert("Asia/Kolkata")
    return d

def analyse(d, fast, slow):
    d = d.copy()
    c = d["Close"]
    d["Fast"] = c.rolling(fast).mean()
    d["Slow"] = c.rolling(slow).mean()
    diff = c.diff()
    gain = diff.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + gain / loss)
    prev = c.shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - prev).abs(),
                    (d["Low"] - prev).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["BUY"] = (c > d["Fast"]) & (d["Fast"] > d["Slow"]) & d["RSI"].between(50, 65)
    d["AVOID"] = (c < d["Slow"]) & (d["Fast"] < d["Slow"])
    return d.dropna(subset=["Slow"])

def signal(row):
    if row["BUY"]:
        return "🟢 BUY"
    if row["AVOID"]:
        return "🔴 AVOID"
    return "🟡 WAIT"

def backtest(d, mult, intraday):
    cash, qty, stop, trades = 1.0, 0.0, 0.0, []
    start = 1.0
    days = d.index.date
    for i in range(1, len(d)):
        row, prev = d.iloc[i], d.iloc[i - 1]
        same_day = days[i] == days[i - 1]
        if qty == 0 and prev["BUY"] and (same_day or not intraday):
            start = cash
            qty = cash * 0.9985 / row["Open"]
            stop = row["Open"] - mult * prev["ATR"]
        if qty > 0:
            last_bar = intraday and (i == len(d) - 1 or days[i] != days[i + 1])
            price = None
            if row["Low"] <= stop:
                price = min(row["Open"], stop)
            elif row["AVOID"] or last_bar:
                price = row["Close"]
            if price is not None:
                cash = qty * price * 0.9985
                trades.append(cash / start - 1)
                qty = 0.0
    value = cash if qty == 0 else qty * d["Close"].iloc[-1]
    wins = sum(t > 0 for t in trades)
    return ((value - 1) * 100,
            (d["Close"].iloc[-1] / d["Close"].iloc[0] - 1) * 100,
            len(trades),
            wins / len(trades) * 100 if trades else 0)

# ---------- निवड ----------
st.title("📈 Stock Signal")
names = {}
if os.path.exists("EQUITY_L.csv"):
    t = pd.read_csv("EQUITY_L.csv")
    names = dict(zip(t["SYMBOL"], t["NAME OF COMPANY"]))
if names:
    opts = list(names)
    symbol = st.selectbox("Stock निवडा", opts, index=opts.index("RELIANCE"),
                          format_func=lambda s: f"{s} - {names[s]}")
else:
    symbol = st.text_input("NSE symbol", "RELIANCE").strip().upper()
mode = st.radio("Mode", list(MODES), index=1, horizontal=True)
period, interval, fast, slow, mult = MODES[mode]

# ---------- ताजा भाव ----------
@st.fragment(run_every=60)
def live_price(sym):
    d = load(sym, "5d", "1m")
    if d.empty:
        st.info("ताजा भाव मिळाला नाही")
        return
    closes = d["Close"].groupby(d.index.date).last()
    p = closes.iloc[-1]
    change = None
    if len(closes) > 1:
        old = closes.iloc[-2]
        change = f"{p - old:+.2f} ({(p / old - 1) * 100:+.2f}%)"
    st.metric(f"{sym} ({d.index[-1]:%d-%m %H:%M})", f"₹{p:,.2f}", change)

live_price(symbol)

# ---------- Chart ----------
ranges = {"1D": ("1d", "5m"), "1W": ("5d", "15m"), "1M": ("1mo", "1d"),
          "1Y": ("1y", "1d"), "5Y": ("5y", "1wk")}
rng = st.radio("कालावधी", list(ranges), index=2, horizontal=True)
h = load(symbol, *ranges[rng])
if not h.empty:
    fmt = "%d-%m %H:%M" if rng in ("1D", "1W") else "%d-%m-%y"
    fig = go.Figure(go.Candlestick(
        x=h.index.strftime(fmt), open=h["Open"], high=h["High"],
        low=h["Low"], close=h["Close"]))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_rangeslider_visible=False)
    fig.update_xaxes(type="category", nticks=5)
    st.plotly_chart(fig, use_container_width=True)

# ---------- Signal ----------
raw = load(symbol, period, interval)
if len(raw) <= slow + 2:
    st.error("पुरेसा data नाही")
    st.stop()
df = analyse(raw, fast, slow)
last = df.iloc[-1]
price = float(last["Close"])
stop = price - mult * float(last["ATR"])
target = price + 2 * (price - stop)

st.subheader(signal(last))
a, b = st.columns(2)
a.metric("Stop-loss", f"₹{stop:,.2f}")
b.metric("Target", f"₹{target:,.2f}")
st.caption(f"RSI: {last['RSI']:.1f} | खरेदीचा सल्ला नाही")

with st.expander("💰 किती shares? (Risk)"):
    capital = st.number_input("भांडवल ₹", 1000, value=10000, step=1000)
    risk = st.slider("Risk %", 0.25, 2.0, 1.0, 0.25)
    if price > stop:
        q = min(int(capital * risk / 100 // (price - stop)), int(capital // price))
        st.write(f"Shares: **{q}** | गुंतवणूक: ₹{q * price:,.0f} | "
                 f"Stop लागला तर तोटा: सुमारे ₹{q * (price - stop):,.0f}")

with st.expander("📊 Backtest"):
    strat, hold, n, win = backtest(df, mult, mode == "Intraday")
    st.write(f"नियम: **{strat:.1f}%** | फक्त hold: **{hold:.1f}%**")
    st.write(f"Trades: {n} | Win rate: {win:.0f}%")

if st.button("📋 आजची signal list", use_container_width=True):
    rows = []
    for s in TOP:
        x = load(s, period, interval)
        if len(x) <= slow + 2:
            continue
        r = analyse(x, fast, slow).iloc[-1]
        rows.append({"Stock": s, "Signal": signal(r),
                     "भाव": round(float(r["Close"]), 2)})
    st.dataframe(rows, hide_index=True)

# ---------- Paper Trading ----------
st.divider()
st.header("🧾 Paper Trading")
ss = st.session_state
ss.setdefault("cash", 10000.0)
ss.setdefault("pos", {})
ss.setdefault("pnl", 0.0)

st.write(f"Cash: ₹{ss.cash:,.2f} | झालेला नफा/तोटा: ₹{ss.pnl:,.2f}")
qty = st.number_input("Shares", 1, value=1)

if st.button(f"🟢 BUY {symbol} @ ₹{price:,.2f}", use_container_width=True):
    if symbol in ss.pos:
        st.warning("हा stock आधीच घेतला आहे")
    elif qty * price > ss.cash:
        st.error("Cash अपुरा आहे")
    else:
        ss.cash -= qty * price
        ss.pos[symbol] = (qty, price)
        st.rerun()

for s, (q, entry) in list(ss.pos.items()):
    x = load(s, "5d", "1d")
    if x.empty:
        continue
    now = float(x["Close"].iloc[-1])
    st.write(f"**{s}** {q} × ₹{entry:,.2f} → ₹{now:,.2f} "
             f"(P/L ₹{(now - entry) * q:,.2f})")
    if st.button(f"🔴 SELL {s}", key=f"sell_{s}"):
        ss.cash += q * now
        ss.pnl += (now - entry) * q
        del ss.pos[s]
        st.rerun()

st.caption("फक्त सराव. App बंद झालं तर नोंदी जाऊ शकतात.")
