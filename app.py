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
st.caption("शैक्षणिक वापरासाठी. हा गुंतवणुकीचा सल्ला नाही.")

STOCKS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
    "SBIN", "ITC", "LT", "BHARTIARTL", "HINDUNILVR"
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
    except (KeyError, ValueError) as e:
        st.warning(f"CSV वाचताना समस्या: {e}")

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
            "Stock Symbol (NSE)",
            "RELIANCE"
        ).strip().upper()

    submitted = st.form_submit_button(
        "🔍 बघा",
        type="primary",
        use_container_width=True
    )

# ---------- Data ----------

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

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(col in df.columns for col in required):
        return pd.DataFrame()

    df = df[required].copy()
    df = df.dropna(subset=["High", "Low", "Close"])

    return df.sort_index()

# ---------- Indicators ----------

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

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0), 100
    )

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain == 0), 50
    )

    return rsi

def calc_atr(df, period=14):
    previous_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    return tr.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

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
    """
    Signal दिवसाच्या closing नंतर तयार होतो.
    पुढच्या दिवसाच्या close-to-close return वर position लागू होते.

    हे simplified backtest आहे.
    Actual next-open execution, slippage, taxes आणि
    ATR stop execution यात समाविष्ट नाही.
    """

    df = df.dropna(
        subset=["SMA20", "SMA50", "RSI", "ATR", "VOL20"]
    ).copy()

    if len(df) < 2:
        return None

    signal = df["BUY"].astype(int)

    position = signal.shift(1).fillna(0)

    daily_return = df["Close"].pct_change().fillna(0)

    turnover = position.diff().abs()
    turnover.iloc[0] = position.iloc[0]

    strategy_return = (
        daily_return * position
        - turnover * charge
    )

    strategy_equity = (1 + strategy_return).cumprod()
    hold_equity = (1 + daily_return).cumprod()

    strategy_total = (strategy_equity.iloc[-1] - 1) * 100
    hold_total = (hold_equity.iloc[-1] - 1) * 100

    max_drawdown = (
        strategy_equity / strategy_equity.cummax() - 1
    ).min() * 100

    return {
        "strategy": strategy_total,
        "hold": hold_total,
        "drawdown": max_drawdown,
        "equity": pd.DataFrame({
            "Strategy": strategy_equity,
            "Buy & Hold": hold_equity
        })
    }

# ---------- Selected Stock ----------

if not symbol:
    st.warning("Stock Symbol टाका.")
    st.stop()

try:
    df = load(symbol, "5y")
except Exception as e:
    st.error(f"Data मिळवताना समस्या: {e}")
    st.stop()

if len(df) < 100:
    st.error("या Stock साठी पुरेसा Data मिळाला नाही.")
    st.stop()

df = indicators(df)

valid = df.dropna(
    subset=["SMA20", "SMA50", "RSI", "ATR", "VOL20"]
)

if valid.empty:
    st.error("Indicators तयार करण्यासाठी Data अपुरा आहे.")
    st.stop()

last = valid.iloc[-1]
price = float(last["Close"])
atr = float(last["ATR"])
rsi = float(last["RSI"])

stop_loss = max(0, price - 2 * atr)
risk = price - stop_loss
target = price + 2 * risk

st.subheader(f"📌 {symbol}")

a, b, c = st.columns(3)

a.metric(
    "सध्याचा उपलब्ध भाव",
    f"₹{price:,.2f}"
)

b.metric(
    "ATR Stop-loss (2× ATR)",
    f"₹{stop_loss:,.2f}"
)

c.metric(
    "काल्पनिक Target (1:2)",
    f"₹{target:,.2f}"
)

st.caption(
    f"Data तारीख: {valid.index[-1]:%d-%m-%Y} | "
    "Target हा अंदाज आहे, हमी नाही."
)

# ---------- Signal ----------

if bool(last["BUY"]):
    st.success(
        "🟢 BUY ZONE: Trend, RSI आणि Volume अटी पूर्ण."
    )

elif bool(last["AVOID"]):
    st.error(
        "🔴 AVOID: किंमत SMA50 खाली आणि Trend कमजोर."
    )

else:
    st.warning(
        "🟡 WAIT: BUY साठी सर्व अटी पूर्ण झालेल्या नाहीत."
    )

st.write(
    f"**RSI:** {rsi:.1f} | "
    f"**ATR:** ₹{atr:.2f} | "
    f"**SMA20:** ₹{last['SMA20']:.2f} | "
    f"**SMA50:** ₹{last['SMA50']:.2f}"
)

# ---------- Chart ----------

st.subheader("📉 Price आणि Moving Averages")

st.line_chart(
    valid[["Close", "SMA20", "SMA50"]].tail(252)
)

# ---------- Backtest ----------

st.subheader("📊 Historical Backtest")

result = backtest(df)

if result:
    x, y, z = st.columns(3)

    x.metric(
        "Strategy Return",
        f"{result['strategy']:.1f}%"
    )

    y.metric(
        "Buy & Hold Return",
        f"{result['hold']:.1f}%"
    )

    z.metric(
        "Max Drawdown",
        f"{result['drawdown']:.1f}%"
    )

    st.line_chart(result["equity"])

    st.caption(
        "Backtest मध्ये प्रत्येक position बदलासाठी "
        "0.15% अंदाजे charge आहे. Tax, slippage, "
        "actual execution आणि ATR stop-loss लागू केलेला नाही."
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
            data = load(s, "5y")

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

            bt = backtest(data)

            rows.append({
                "Stock": s,
                "Signal": signal,
                "भाव ₹": round(float(latest["Close"]), 2),
                "RSI": round(float(latest["RSI"]), 1),
                "Stop-loss ₹": round(
                    max(
                        0,
                        float(latest["Close"])
                        - 2 * float(latest["ATR"])
                    ), 2
                ),
                "Strategy %": (
                    round(bt["strategy"], 1) if bt else None
                ),
                "Hold %": (
                    round(bt["hold"], 1) if bt else None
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

        st.caption(
            "Signal List मध्ये BUY, WAIT आणि AVOID "
            "सर्व शेअर्स दाखवले आहेत."
        )
    else:
        st.info("Signal List साठी Data उपलब्ध नाही.")
        
