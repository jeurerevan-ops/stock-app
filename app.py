import os
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Stock Signal Pro",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Signal Pro")
st.caption("शैक्षणिक वापरासाठी. गुंतवणुकीचा सल्ला नाही.")

STOCKS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK",
    "ICICIBANK", "SBIN", "ITC", "LT",
    "BHARTIARTL", "HINDUNILVR"
]

# ---------- Stock Selection ----------

names = {}

if os.path.exists("EQUITY_L.csv"):
    try:
        t = pd.read_csv("EQUITY_L.csv")
        names = dict(zip(
            t["SYMBOL"].astype(str),
            t["NAME OF COMPANY"].astype(str)
        ))
    except (KeyError, ValueError):
        st.warning("Stock list CSV मध्ये समस्या आहे.")

with st.form("search"):
    if names:
        opts = list(names)
        default = opts.index("RELIANCE") if "RELIANCE" in opts else 0

        symbol = st.selectbox(
            "Stock निवडा",
            opts,
            index=default,
            format_func=lambda s: f"{s} - {names[s]}"
        )
    else:
        symbol = st.text_input(
            "NSE Stock Symbol",
            "RELIANCE"
        ).strip().upper()

    st.form_submit_button(
        "🔍 बघा",
        type="primary",
        use_container_width=True
    )

# ---------- Download Data ----------

@st.cache_data(ttl=3600, show_spinner=False)
def load(symbol, period="5y"):
    df = yf.download(
        symbol + ".NS",
        period=period,
        auto_adjust=True,
        multi_level_index=False,
        progress=False
    )

    if df.empty:
        return pd.DataFrame()

    cols = ["Open", "High", "Low", "Close", "Volume"]

    if not all(c in df.columns for c in cols):
        return pd.DataFrame()

    return df[cols].dropna(
        subset=["High", "Low", "Close"]
    ).sort_index()

# ---------- RSI ----------

def calc_rsi(close, period=14):
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - 100 / (1 + rs)

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0), 100
    )

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain == 0), 50
    )

    return rsi

# ---------- ATR ----------

def calc_atr(df, period=14):
    prev_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)

    return tr.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

# ---------- Indicators ----------

def indicators(df):
    df = df.copy()

    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()

    df["RSI"] = calc_rsi(df["Close"])
    df["ATR"] = calc_atr(df)

    df["VOL20"] = df["Volume"].rolling(20).mean()

    df["BUY"] = (
        (df["Close"] > df["SMA20"]) &
        (df["SMA20"] > df["SMA50"]) &
        (df["RSI"] >= 50) &
        (df["RSI"] <= 65) &
        (df["Volume"] > df["VOL20"])
    )

    df["AVOID"] = (
        (df["Close"] < df["SMA50"]) &
        (df["SMA20"] < df["SMA50"])
    )

    return df

# ---------- Backtesting ----------

def backtest(df, charge=0.0015):
    df = df.dropna(
        subset=["SMA20", "SMA50", "RSI", "ATR", "VOL20"]
    ).copy()

    if len(df) < 2:
        return None

    position = df["BUY"].astype(int).shift(1).fillna(0)

    daily_return = df["Close"].pct_change().fillna(0)

    turnover = position.diff().abs()
    turnover.iloc[0] = position.iloc[0]

    net = daily_return * position - turnover * charge

    strategy = (1 + net).cumprod()
    hold = (1 + daily_return).cumprod()

    drawdown = (
        strategy / strategy.cummax() - 1
    ).min() * 100

    return {
        "strategy": (strategy.iloc[-1] - 1) * 100,
        "hold": (hold.iloc[-1] - 1) * 100,
        "drawdown": drawdown,
        "equity": pd.DataFrame({
            "Strategy": strategy,
            "Buy & Hold": hold
        })
    }

# ---------- Selected Stock ----------

if not symbol:
    st.warning("Stock Symbol टाका.")
    st.stop()

try:
    df = load(symbol)
except Exception as e:
    st.error(f"Data Error: {e}")
    st.stop()

if len(df) < 100:
    st.error("पुरेसा Stock Data मिळाला नाही.")
    st.stop()

df = indicators(df)

valid = df.dropna(
    subset=["SMA20", "SMA50", "RSI", "ATR", "VOL20"]
)

if valid.empty:
    st.error("Indicators तयार झाले नाहीत.")
    st.stop()

last = valid.iloc[-1]

price = float(last["Close"])
atr = float(last["ATR"])
rsi = float(last["RSI"])

stop_loss = max(0, price - 2 * atr)
risk_per_share = price - stop_loss
target = price + 2 * risk_per_share

st.subheader(f"📌 {symbol}")

a, b, c = st.columns(3)

a.metric("शेअर भाव", f"₹{price:,.2f}")
b.metric("ATR Stop-loss", f"₹{stop_loss:,.2f}")
c.metric("Target (1:2)", f"₹{target:,.2f}")

st.caption(
    f"Data तारीख: {valid.index[-1]:%d-%m-%Y}"
)

# ---------- BUY / WAIT / AVOID ----------

if bool(last["BUY"]):
    st.success(
        "🟢 BUY: खरेदीच्या सर्व अटी पूर्ण आहेत."
    )
elif bool(last["AVOID"]):
    st.error(
        "🔴 AVOID: शेअरचा Trend कमजोर आहे."
    )
else:
    st.warning(
        "🟡 WAIT: सध्या खरेदीच्या सर्व अटी पूर्ण नाहीत."
    )

st.write(
    f"RSI: {rsi:.1f} | "
    f"ATR: ₹{atr:.2f} | "
    f"SMA20: ₹{last['SMA20']:.2f} | "
    f"SMA50: ₹{last['SMA50']:.2f}"
)

# ---------- Investment Calculator ----------

st.divider()
st.subheader("💰 Investment Calculator")

investment = st.number_input(
    "किती रुपये गुंतवायचे?",
    min_value=100.0,
    max_value=10000000.0,
    value=10000.0,
    step=1000.0
)

quantity = int(investment // price)

total_cost = quantity * price
unused = investment - total_cost

possible_loss = quantity * risk_per_share
possible_profit = quantity * (target - price)

if quantity < 1:
    st.warning("या रकमेत एकही शेअर घेता येणार नाही.")
else:
    x, y = st.columns(2)

    x.metric("खरेदी करता येणारे शेअर्स", quantity)
    y.metric("एकूण गुंतवणूक", f"₹{total_cost:,.2f}")

    x, y = st.columns(2)

    x.metric(
        "🛑 Stop-loss वर अंदाजे नुकसान",
        f"₹{possible_loss:,.2f}"
    )

    y.metric(
        "🎯 Target वर अंदाजे नफा",
        f"₹{possible_profit:,.2f}"
    )

    st.caption(
        f"शिल्लक रक्कम: ₹{unused:,.2f} | "
        "Brokerage आणि Tax धरलेले नाहीत. "
        "Gap-down झाल्यास नुकसान जास्त होऊ शकते."
    )

# ---------- Chart ----------

st.divider()
st.subheader("📉 Price Chart")

st.line_chart(
    valid[["Close", "SMA20", "SMA50"]].tail(252)
)

# ---------- Backtest ----------

st.subheader("📊 Historical Backtest")

bt = backtest(df)

if bt:
    a, b, c = st.columns(3)

    a.metric(
        "Strategy Return",
        f"{bt['strategy']:.1f}%"
    )

    b.metric(
        "Buy & Hold Return",
        f"{bt['hold']:.1f}%"
    )

    c.metric(
        "Max Drawdown",
        f"{bt['drawdown']:.1f}%"
    )

    st.line_chart(bt["equity"])

    st.caption(
        "Backtest हा simplified आहे. "
        "Actual ATR Stop-loss execution, "
        "slippage आणि tax धरलेले नाहीत."
    )

# ---------- Signal List ----------

st.divider()

if st.button(
    "📋 आजची Signal List",
    use_container_width=True
):
    rows = []

    progress = st.progress(0)

    for i, s in enumerate(STOCKS):
        progress.progress((i + 1) / len(STOCKS))

        try:
            data = load(s)

            if len(data) < 100:
                continue

            data = indicators(data)

            clean = data.dropna(
                subset=[
                    "SMA20", "SMA50",
                    "RSI", "ATR", "VOL20"
                ]
            )

            if clean.empty:
                continue

            latest = clean.iloc[-1]

            if latest["BUY"]:
                signal = "🟢 BUY"
            elif latest["AVOID"]:
                signal = "🔴 AVOID"
            else:
                signal = "🟡 WAIT"

            result = backtest(data)

            rows.append({
                "Stock": s,
                "Signal": signal,
                "भाव ₹": round(
                    float(latest["Close"]), 2
                ),
                "RSI": round(
                    float(latest["RSI"]), 1
                ),
                "Stop-loss ₹": round(
                    max(
                        0,
                        float(latest["Close"])
                        - 2 * float(latest["ATR"])
                    ), 2
                ),
                "Strategy %": (
                    round(result["strategy"], 1)
                    if result else None
                ),
                "Hold %": (
                    round(result["hold"], 1)
                    if result else None
                )
            })

        except Exception as e:
            st.warning(f"{s}: {e}")

    progress.empty()

    if rows:
        result_df = pd.DataFrame(rows)

        order = {
            "🟢 BUY": 0,
            "🟡 WAIT": 1,
            "🔴 AVOID": 2
        }

        result_df["_order"] = (
            result_df["Signal"].map(order)
        )

        result_df = result_df.sort_values(
            "_order"
        ).drop(columns="_order")

        st.dataframe(
            result_df,
            hide_index=True,
            use_container_width=True
        )

    else:
        st.info("Stock Data उपलब्ध नाही.")
        
