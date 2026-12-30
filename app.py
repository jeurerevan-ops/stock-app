import os
import time
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Signal", page_icon="📈")

# mode: (period, interval, fast, slow, ATR multiplier)
MODES = {"Intraday": ("1mo", "5m", 9, 21, 1.5),
         "Swing": ("5y", "1d", 20, 50, 2.0),
         "Long Term": ("10y", "1wk", 10, 40, 3.0)}

# market list मिळाली नाही तरच वापरायची backup list
BACKUP = """RELIANCE TCS INFY HDFCBANK ICICIBANK SBIN ITC LT BHARTIARTL
HINDUNILVR AXISBANK KOTAKBANK BAJFINANCE MARUTI SUNPHARMA TITAN NTPC ONGC
POWERGRID TATASTEEL JSWSTEEL HCLTECH WIPRO TECHM COALINDIA M&M""".split()

# ---------- Data ----------
def clean(d):
    if d.empty:
        return d
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    if d.index.tz is not None:
        d.index = d.index.tz_convert("Asia/Kolkata")
    return d

def fetch(sym, period, interval):
    return clean(yf.download(sym + ".NS", period=period, interval=interval,
                             auto_adjust=True, multi_level_index=False,
                             progress=False))

@st.cache_data(ttl=60, show_spinner=False)
def load(sym, period, interval):
    return fetch(sym, period, interval)

@st.cache_data(ttl=8, show_spinner=False)
def live(sym):
    return fetch(sym, "5d", "1m")

@st.cache_data(ttl=120, show_spinner=False)
def active_stocks():
    Q = yf.EquityQuery
    q = Q("and", [Q("eq", ["region", "in"]),
                  Q("eq", ["exchange", "NSI"]),
                  Q("gt", ["intradaymarketcap", 100_000_000_000])])
    res = yf.screen(q, sortField="dayvolume", sortAsc=False, size=50)
    return [x["symbol"] for x in res["quotes"] if x["symbol"].endswith(".NS")]

@st.cache_data(ttl=120, show_spinner=False)
def scan_data(tickers, period, interval):
    return yf.download(list(tickers), period=period, interval=interval,
                       auto_adjust=True, group_by="ticker", progress=False)

# ---------- हिशोब ----------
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

def market_hours():
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    return now.weekday() < 5 and "09:15" <= now.strftime("%H:%M") <= "15:30"

def market_open(last_time):
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    return market_hours() and now - last_time < pd.Timedelta(minutes=20)

def backtest(d, mult, intraday):
    cash, qty, stop, start, trades = 1.0, 0.0, 0.0, 1.0, []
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
    hold = (d["Close"].iloc[-1] / d["Close"].iloc[0] - 1) * 100
    return (value - 1) * 100, hold, len(trades)

# ---------- निवड ----------
st.title("📈 Stock Signal")
names = {}
if os.path.exists("EQUITY_L.csv"):
    t = pd.read_csv("EQUITY_L.csv")
    names = dict(zip(t["SYMBOL"], t["NAME OF COMPANY"]))
if names:
    if "symbol" not in st.session_state:
        saved = st.query_params.get("s", "RELIANCE")
        st.session_state.symbol = saved if saved in names else "RELIANCE"
    symbol = st.selectbox("🔍 Stock शोधा", list(names), key="symbol",
                          format_func=lambda s: f"{s} - {names[s]}")
    st.query_params["s"] = symbol
else:
    symbol = st.text_input("NSE symbol", "RELIANCE").strip().upper()

mode = st.radio("Mode", list(MODES), index=1, horizontal=True)
period, interval, fast, slow, mult = MODES[mode]
capital = st.number_input("💰 भांडवल ₹", 1000, value=10000, step=1000)
risk = st.slider("एका trade ला Risk %", 0.25, 2.0, 1.0, 0.25)

def size(price, gap):
    if gap <= 0:
        return 0
    return min(int(capital * risk / 100 // gap), int(capital // price))

# ---------- Live भाव + निर्णय ----------
@st.fragment(run_every=10)
def decision(sym):
    now = live(sym)
    raw = load(sym, period, interval)
    if now.empty or len(raw) <= slow + 2:
        st.error("पुरेसा data मिळाला नाही")
        return
    closes = now["Close"].groupby(now.index.date).last()
    p = float(closes.iloc[-1])
    change = None
    if len(closes) > 1:
        old = closes.iloc[-2]
        change = f"{p - old:+.2f} ({(p / old - 1) * 100:+.2f}%)"
    st.metric(f"{sym} ({now.index[-1]:%d-%m %H:%M})", f"₹{p:,.2f}", change)
    st.caption(f"🔄 शेवटचं तपासलं: {pd.Timestamp.now(tz='Asia/Kolkata'):%H:%M:%S}")

    r = analyse(raw, fast, slow).iloc[-1]
    if not market_open(now.index[-1]):
        st.info("⏸️ Market बंद आहे किंवा भाव जुना आहे. आत्ता निर्णय घेऊ नका.")
    elif r["BUY"]:
        st.success("## 🟢 BUY अटी पूर्ण")
        gap = mult * float(r["ATR"])
        st.write(f"Shares: **{size(p, gap)}** | Stop-loss: **₹{p - gap:,.2f}** | "
                 f"Target: **₹{p + 2 * gap:,.2f}**")
    elif r["AVOID"]:
        st.error("## 🔴 घेऊ नका")
    else:
        st.warning("## 🟡 थांबा")

    tick = lambda ok: "✅" if ok else "❌"
    st.write(f"{tick(r['Close'] > r['Fast'])} भाव छोट्या average च्या वर  \n"
             f"{tick(r['Fast'] > r['Slow'])} छोटी average मोठ्या average च्या वर  \n"
             f"{tick(50 <= r['RSI'] <= 65)} RSI 50 ते 65 मध्ये ({r['RSI']:.0f})")

decision(symbol)

# ---------- Automatic list ----------
@st.fragment(run_every=120)
def auto_list():
    st.subheader("📋 आत्ता अटीत बसणारे stocks")
    try:
        tickers = active_stocks()
        source = "जास्त volume वाले"
    except Exception:
        tickers = []
    if not tickers:
        tickers = [s + ".NS" for s in BACKUP]
        source = "backup list मधले"
    data = scan_data(tuple(tickers), period, interval)

    rows = []
    for t in tickers:
        try:
            x = clean(data[t])
        except KeyError:
            continue
        if len(x) <= slow + 2:
            continue
        d = analyse(x, fast, slow)
        r = d.iloc[-1]
        if not r["BUY"]:
            continue
        p, gap = float(r["Close"]), mult * float(r["ATR"])
        strat, hold, n = backtest(d, mult, mode == "Intraday")
        rows.append({"Stock": t[:-3], "भाव": round(p, 2),
                     "Shares": size(p, gap), "Stop-loss": round(p - gap, 2),
                     "नियम %": round(float(strat), 1),
                     "hold %": round(float(hold), 1)})
    if not market_hours():
        st.info("⏸️ Market बंद आहे. ही list जुन्या भावावर आहे.")
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("आत्ता एकही stock अटीत बसत नाही.")
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    st.caption(f"{now:%H:%M} ला {len(tickers)} {source} stocks तपासले. "
               "खरेदीचा सल्ला नाही.")

auto_list()

# ---------- नियम किती चालला ----------
raw = load(symbol, period, interval)
if len(raw) > slow + 2:
    strat, hold, n = backtest(analyse(raw, fast, slow), mult, mode == "Intraday")
    st.subheader(f"📊 {symbol} वर हा नियम किती चालला?")
    st.write(f"नियम: **{strat:.1f}%** | फक्त hold: **{hold:.1f}%** | Trades: {n}")
    if strat <= 0 or strat < hold:
        st.warning("⚠️ या stock वर हा नियम फायद्याचा किंवा hold पेक्षा चांगला ठरला नाही.")

# ---------- Chart ----------
ranges = {"1D": ("1d", "5m"), "1W": ("5d", "15m"), "1M": ("1mo", "1d"),
          "1Y": ("1y", "1d"), "5Y": ("5y", "1wk")}
rng = st.radio("Chart", list(ranges), index=2, horizontal=True)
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

# ---------- Paper Trading ----------
st.divider()
st.header("🧾 Paper Trading")
ss = st.session_state
ss.setdefault("cash", 10000.0)
ss.setdefault("pos", {})
ss.setdefault("pnl", 0.0)
st.write(f"Cash: ₹{ss.cash:,.2f} | झालेला नफा/तोटा: ₹{ss.pnl:,.2f}")
qty = st.number_input("Shares", 1, value=1)

if st.button(f"🟢 Paper BUY {symbol}", use_container_width=True):
    now = live(symbol)
    if now.empty:
        st.error("भाव मिळाला नाही")
    elif symbol in ss.pos:
        st.warning("हा stock आधीच घेतला आहे")
    elif qty * now["Close"].iloc[-1] > ss.cash:
        st.error("Cash अपुरा आहे")
    else:
        p = float(now["Close"].iloc[-1])
        ss.cash -= qty * p
        ss.pos[symbol] = (qty, p)
        st.rerun()

for s, (q, entry) in list(ss.pos.items()):
    now = live(s)
    if now.empty:
        continue
    p = float(now["Close"].iloc[-1])
    st.write(f"**{s}** {q} × ₹{entry:,.2f} → ₹{p:,.2f} (P/L ₹{(p - entry) * q:,.2f})")
    if st.button(f"🔴 SELL {s}", key=f"sell_{s}"):
        ss.cash += q * p
        ss.pnl += (p - entry) * q
        del ss.pos[s]
        st.rerun()

st.caption("शिकण्यासाठी. खरेदीचा सल्ला नाही. App बंद झालं तर नोंदी जाऊ शकतात.")

# ---------- Auto refresh ----------
@st.fragment(run_every=30)
def auto_refresh():
    if time.time() - st.session_state.last_run >= 25:
        st.rerun()

st.session_state.last_run = time.time()
auto_refresh()
