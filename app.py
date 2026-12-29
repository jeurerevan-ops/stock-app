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
st.caption("Paper Trading | Educational use only")

STOCKS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK",
    "ICICIBANK", "SBIN", "ITC", "LT",
    "BHARTIARTL", "HINDUNILVR"
]

MODES = {
    "🔴 Intraday": {
        "period": "1mo",
        "interval": "5m",
        "fast": 9,
        "slow": 21,
        "atr_mult": 1.5,
        "min_bars": 60
    },
    "🟢 Swing": {
        "period": "5y",
        "interval": "1d",
        "fast": 20,
        "slow": 50,
        "atr_mult": 2.0,
        "min_bars": 100
    },
    "🔵 Long Term": {
        "period": "10y",
        "interval": "1wk",
        "fast": 10,
        "slow": 40,
        "atr_mult": 3.0,
        "min_bars": 80
    }
}

# ---------- Settings ----------

mode = st.selectbox(
    "Trading Mode निवडा",
    list(MODES.keys())
)

cfg = MODES[mode]

capital = st.number_input(
    "💰 एकूण भांडवल ₹",
    min_value=1000.0,
    max_value=10000000.0,
    value=10000.0,
    step=1000.0
)

risk_pct = st.slider(
    "एका Trade साठी नियोजित Risk %",
    0.25, 2.0, 1.0, 0.25
)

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
        st.warning("CSV मध्ये समस्या आहे.")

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
        "NSE Symbol",
        "RELIANCE"
    ).strip().upper()

# ---------- Download ----------

@st.cache_data(ttl=900, show_spinner=False)
def load(symbol, period, interval):
    df = yf.download(
        symbol + ".NS",
        period=period,
        interval=interval,
        auto_adjust=True,
        multi_level_index=False,
        progress=False
    )

    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    cols = ["Open", "High", "Low", "Close", "Volume"]

    if not all(c in df.columns for c in cols):
        return pd.DataFrame()

    df = df[cols].copy()

    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df.dropna(
        subset=["Open", "High", "Low", "Close"]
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
    prev = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev).abs(),
        (df["Low"] - prev).abs()
    ], axis=1).max(axis=1)

    return tr.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

# ---------- Indicators ----------

def indicators(df, mode, cfg):
    df = df.copy()

    df["RSI"] = calc_rsi(df["Close"])
    df["ATR"] = calc_atr(df)
    df["VOL20"] = df["Volume"].rolling(20).mean()

    if mode == "🔴 Intraday":
        df["Fast"] = df["Close"].ewm(
            span=9, adjust=False
        ).mean()

        df["Slow"] = df["Close"].ewm(
            span=21, adjust=False
        ).mean()

        # Daily session VWAP
        dates = pd.Index(df.index.date)

        typical = (
            df["High"] + df["Low"] + df["Close"]
        ) / 3

        pv = typical * df["Volume"]

        cum_pv = pv.groupby(dates).cumsum()
        cum_vol = df["Volume"].groupby(dates).cumsum()

        df["VWAP"] = cum_pv / cum_vol.replace(0, np.nan)

        trend = (
            (df["Close"] > df["VWAP"]) &
            (df["Fast"] > df["Slow"])
        )

        weak = (
            (df["Close"] < df["VWAP"]) &
            (df["Fast"] < df["Slow"])
        )

    else:
        df["Fast"] = df["Close"].rolling(
            cfg["fast"]
        ).mean()

        df["Slow"] = df["Close"].rolling(
            cfg["slow"]
        ).mean()

        trend = (
            (df["Close"] > df["Fast"]) &
            (df["Fast"] > df["Slow"])
        )

        weak = (
            (df["Close"] < df["Slow"]) &
            (df["Fast"] < df["Slow"])
        )

    rsi_ok = (
        (df["RSI"] >= 50) &
        (df["RSI"] <= 65)
    )

    volume_ok = df["Volume"] > df["VOL20"]

    df["BUY"] = trend & rsi_ok & volume_ok

    # Strong BUY साठी अतिरिक्त breakout condition
    previous_high = df["High"].rolling(20).max().shift(1)

    df["STRONG_BUY"] = (
        df["BUY"] &
        (df["Close"] > previous_high)
    )

    df["AVOID"] = weak

    return df

# ---------- Signal ----------

def get_signal(row):
    if bool(row["STRONG_BUY"]):
        return "🟢 STRONG BUY"

    if bool(row["BUY"]):
        return "🟢 BUY"

    if bool(row["AVOID"]):
        return "🔴 AVOID"

    return "🟡 WAIT"

# ---------- Backtest ----------

def backtest(df, mode, charge=0.0015):
    """
    Simplified signal-following backtest.

    Signals use completed bars.
    Position applies from next bar.

    Intraday positions are closed at session end.
    ATR stop and target are NOT executed here.
    """

    clean = df.dropna(
        subset=["Fast", "Slow", "RSI", "ATR", "VOL20"]
    ).copy()

    if len(clean) < 3:
        return None

    signal = clean["BUY"].astype(int)

    position = signal.shift(1).fillna(0)

    if mode == "🔴 Intraday":
        session = pd.Series(
            clean.index.date,
            index=clean.index
        )

        same_day = session.eq(session.shift(1))
        position = position.where(same_day, 0)

    returns = clean["Close"].pct_change().fillna(0)

    # No overnight returns in intraday mode
    if mode == "🔴 Intraday":
        returns = returns.where(same_day, 0)

    turnover = position.diff().abs().fillna(0)
    turnover.iloc[0] = position.iloc[0]

    net = position * returns - turnover * charge

    strategy = (1 + net).cumprod()
    hold = (1 + clean["Close"].pct_change().fillna(0)).cumprod()

    drawdown = (
        strategy / strategy.cummax() - 1
    ).min() * 100

    # Approximate completed position segments
    starts = (position == 1) & (position.shift(1).fillna(0) == 0)
    ends = (position == 0) & (position.shift(1).fillna(0) == 1)

    trade_returns = []
    active = False
    wealth = 1.0

    for i in range(len(position)):
        if starts.ilocactive = True
            wealth = 1.0

        if active:
            wealth *= (1 + float(net.iloc[i]))

        if ends.iloc[i] and active:
            trade_returns.append(wealth - 1)
            active = False

    wins = sum(x > 0 for x in trade_returns)
    total = len(trade_returns)

    win_rate = 100 * wins / total if total else None

    gains = sum(x for x in trade_returns if x > 0)
    losses = abs(sum(x for x in trade_returns if x < 0))

    profit_factor = gains / losses if losses > 0 else None

    return {
        "strategy": (strategy.iloc[-1] - 1) * 100,
        "hold": (hold.iloc[-1] - 1) * 100,
        "drawdown": drawdown,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "trades": total,
        "equity": pd.DataFrame({
            "Strategy": strategy,
            "Buy & Hold": hold
        })
    }

# ---------- Main Stock ----------

if not symbol:
    st.warning("Stock निवडा.")
    st.stop()

try:
    df = load(
        symbol,
        cfg["period"],
        cfg["interval"]
    )
except Exception as e:
    st.error(f"Data Error: {e}")
    st.stop()

if len(df) < cfg["min_bars"]:
    st.error(
        "या Mode साठी पुरेसा Data मिळाला नाही. "
        "दुसरा Stock किंवा Mode निवडा."
    )
    st.stop()

df = indicators(df, mode, cfg)

required = ["Fast", "Slow", "RSI", "ATR", "VOL20"]

if mode == "🔴 Intraday":
    required.append("VWAP")

valid = df.dropna(subset=required)

if valid.empty:
    st.error("Indicators साठी Data अपुरा आहे.")
    st.stop()

last = valid.iloc[-1]

price = float(last["Close"])
atr = float(last["ATR"])

stop_loss = max(
    0,
    price - cfg["atr_mult"] * atr
)

risk_per_share = price - stop_loss
target = price + 2 * risk_per_share

signal = get_signal(last)

st.divider()
st.subheader(f"📌 {symbol} | {mode}")

a, b, c = st.columns(3)

a.metric("भाव", f"₹{price:,.2f}")
b.metric("Stop-loss", f"₹{stop_loss:,.2f}")
c.metric("Target 1:2", f"₹{target:,.2f}")

st.caption(
    f"Data: {valid.index[-1]} | "
    "हा शेवटचा उपलब्ध bar आहे, live quote असेलच असे नाही."
)

if signal == "🟢 STRONG BUY":
    st.success("🟢 STRONG BUY: अतिरिक्त Breakout अट पूर्ण.")

elif signal == "🟢 BUY":
    st.success("🟢 BUY: खरेदीच्या तांत्रिक अटी पूर्ण.")

elif signal == "🔴 AVOID":
    st.error("🔴 AVOID: Trend कमजोर आहे.")

else:
    st.warning("🟡 WAIT: सर्व खरेदीच्या अटी पूर्ण नाहीत.")

st.write(
    f"RSI: {last['RSI']:.1f} | "
    f"ATR: ₹{atr:.2f}"
)

# ---------- Investment Calculator ----------

st.divider()
st.subheader("💰 Risk Management Calculator")

risk_budget = capital * risk_pct / 100

if price <= 0 or risk_per_share <= 0:
    st.warning("Risk Calculation उपलब्ध नाही.")
else:
    affordable_qty = int(capital // price)

    risk_qty = int(risk_budget // risk_per_share)

    quantity = min(affordable_qty, risk_qty)

    investment = quantity * price
    planned_loss = quantity * risk_per_share
    planned_profit = quantity * (target - price)

    a, b = st.columns(2)

    a.metric(
        "Risk Budget",
        f"₹{risk_budget:,.2f}"
    )

    b.metric(
        "नियोजित Shares",
        quantity
    )

    a, b = st.columns(2)

    a.metric(
        "गुंतवणूक",
        f"₹{investment:,.2f}"
    )

    b.metric(
        "Stop-loss वर नुकसान",
        f"₹{planned_loss:,.2f}"
    )

    st.metric(
        "Target वर संभाव्य नफा",
        f"₹{planned_profit:,.2f}"
    )

    if quantity == 0:
        st.info(
            "या भांडवलात आणि Risk Limit मध्ये "
            "एकही शेअर घेणे शक्य नाही."
        )

    st.caption(
        "हे नियोजन आहे, नुकसानाची कमाल हमी नाही. "
        "Gap, slippage आणि charges मुळे नुकसान वाढू शकते."
    )

# ---------- Chart ----------

st.divider()
st.subheader("📉 Price Chart")

chart_cols = ["Close", "Fast", "Slow"]

if mode == "🔴 Intraday":
    chart_cols.append("VWAP")

chart = valid[chart_cols].tail(250).copy()

# Numeric X axis avoids timezone/chart rendering issues
chart = chart.reset_index(drop=True)

st.line_chart(chart)

# ---------- Backtesting ----------

st.divider()
st.subheader("📊 Historical Backtest")

bt = backtest(df, mode)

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

    a, b, c = st.columns(3)

    a.metric(
        "Completed Trades",
        bt["trades"]
    )

    a2 = (
        f"{bt['win_rate']:.1f}%"
        if bt["win_rate"] is not None
        else "N/A"
    )

    b.metric("Win Rate", a2)

    pf = (
        f"{bt['profit_factor']:.2f}"
        if bt["profit_factor"] is not None
        else "N/A"
    )

    c.metric("Profit Factor", pf)

    st.line_chart(bt["equity"])

    st.caption(
        "Simplified Backtest: ATR stop/target execution, "
        "tax, slippage आणि realistic fill prices नाहीत. "
        "Win Rate आणि Profit Factor हे अंदाजे आहेत."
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
            data = load(
                s,
                cfg["period"],
                cfg["interval"]
            )

            if len(data) < cfg["min_bars"]:
                continue

            data = indicators(data, mode, cfg)

            clean = data.dropna(subset=required)

            if clean.empty:
                continue

            row = clean.iloc[-1]

            p = float(row["Close"])
            a = float(row["ATR"])

            sl = max(
                0,
                p - cfg["atr_mult"] * a
            )

            rows.append({
                "Stock": s,
                "Signal": get_signal(row),
                "भाव ₹": round(p, 2),
                "RSI": round(float(row["RSI"]), 1),
                "Stop-loss ₹": round(sl, 2),
                "Data": str(clean.index[-1])
            })

        except Exception as e:
            st.warning(f"{s}: {e}")

    progress.empty()

    if rows:
        result = pd.DataFrame(rows)

        order = {
            "🟢 STRONG BUY": 0,
            "🟢 BUY": 1,
            "🟡 WAIT": 2,
            "🔴 AVOID": 3
        }

        result["_order"] = result["Signal"].map(order)

        result = result.sort_values(
            "_order"
        ).drop(columns="_order")

        st.dataframe(
            result,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "ही यादी निवडलेल्या Trading Mode नुसार आहे. "
            "सर्व Signals शेवटच्या उपलब्ध डेटावर आधारित आहेत."
        )

    else:
        st.info("या Mode साठी Stock Data उपलब्ध नाही.")
        
