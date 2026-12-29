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
    "एका Trade साठी Risk %",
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

    default = (
        opts.index("RELIANCE")
        if "RELIANCE" in opts else 0
    )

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
        df[c] = pd.to_numeric(
            df[c], errors="coerce"
        )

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

        dates = pd.Index(df.index.date)

        typical = (
            df["High"] +
            df["Low"] +
            df["Close"]
        ) / 3

        pv = typical * df["Volume"]

        cum_pv = pv.groupby(dates).cumsum()

        cum_vol = (
            df["Volume"]
            .groupby(dates)
            .cumsum()
        )

        df["VWAP"] = (
            cum_pv / cum_vol.replace(0, np.nan)
        )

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

    volume_ok = (
        df["Volume"] > df["VOL20"]
    )

    df["BUY"] = trend & rsi_ok & volume_ok

    previous_high = (
        df["High"]
        .rolling(20)
        .max()
        .shift(1)
    )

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

# ---------- Backtesting ----------

def backtest(df, mode, cfg, charge=0.0015):

    clean = df.dropna(
        subset=[
            "Fast", "Slow", "RSI",
            "ATR", "VOL20"
        ]
    ).copy()

    if len(clean) < 3:
        return None

    cash = 1.0
    quantity = 0.0

    entry_value = 0.0
    entry_price = 0.0
    stop = 0.0
    target = 0.0

    trades = []
    equity_values = []

    dates = pd.Index(clean.index.date)

    for i in range(len(clean)):

        row = clean.iloc[i]

        current_open = float(row["Open"])
        high = float(row["High"])
        low = float(row["Low"])
        close = float(row["Close"])

        # Entry uses previous completed bar's signal.
        if i > 0 and quantity == 0:

            previous = clean.iloc[i - 1]

            same_day = dates[i] == dates[i - 1]

            allowed = (
                mode != "🔴 Intraday" or same_day
            )

            if bool(previous["BUY"]) and allowed:

                entry_price = current_open

                atr = float(previous["ATR"])

                stop = max(
                    0,
                    entry_price - cfg["atr_mult"] * atr
                )

                target = (
                    entry_price +
                    2 * (entry_price - stop)
                )

                if entry_price > 0 and stop < entry_price:

                    entry_value = cash

                    # Cost charged on entry
                    quantity = (
                        cash * (1 - charge)
                    ) / entry_price

                    cash = 0.0

        # Manage open trade.
        if quantity > 0:

            exit_price = None

            # Gap through stop/target at bar open
            if current_open <= stop:
                exit_price = current_open

            elif current_open >= target:
                exit_price = current_open

            # Conservative: stop first if both touched
            elif low <= stop:
                exit_price = stop

            elif high >= target:
                exit_price = target

            # Exit when trend becomes weak
            elif bool(row["AVOID"]):
                exit_price = close

            # Intraday: exit at last available bar
            if mode == "🔴 Intraday":

                last_of_day = (
                    i == len(clean) - 1 or
                    dates[i] != dates[i + 1]
                )

                if last_of_day and exit_price is None:
                    exit_price = close

            if exit_price is not None:

                cash = (
                    quantity *
                    exit_price *
                    (1 - charge)
                )

                trade_return = (
                    cash / entry_value - 1
                )

                trades.append(trade_return)

                quantity = 0.0

        equity = (
            cash if quantity == 0
            else quantity * close
        )

        equity_values.append(equity)

    # Mark open trade to market, without assuming exit
    equity = pd.Series(
        equity_values,
        index=clean.index
    )

    hold = (
        clean["Close"] /
        clean["Close"].iloc[0]
    )

    drawdown = (
        equity / equity.cummax() - 1
    ).min() * 100

    wins = sum(x > 0 for x in trades)

    win_rate = (
        100 * wins / len(trades)
        if trades else None
    )

    gains = sum(x for x in trades if x > 0)

    losses = abs(
        sum(x for x in trades if x < 0)
    )

    if losses > 0:
        profit_factor = gains / losses
    elif gains > 0:
        profit_factor = float("inf")
    else:
        profit_factor = None

    return {
        "strategy": (equity.iloc[-1] - 1) * 100,
        "hold": (hold.iloc[-1] - 1) * 100,
        "drawdown": drawdown,
        "trades": len(trades),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "equity": pd.DataFrame({
            "Strategy": equity,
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
        "या Stock साठी पुरेसा Data नाही."
    )
    st.stop()

df = indicators(df, mode, cfg)

required = [
    "Fast", "Slow", "RSI",
    "ATR", "VOL20"
]

if mode == "🔴 Intraday":
    required.append("VWAP")

valid = df.dropna(subset=required)

if valid.empty:
    st.error("Indicators तयार झाले नाहीत.")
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

# ---------- Stock Metrics ----------

st.divider()

st.subheader(f"📌 {symbol} | {mode}")

a, b, c = st.columns(3)

a.metric(
    "शेअर भाव",
    f"₹{price:,.2f}"
)

b.metric(
    "ATR Stop-loss",
    f"₹{stop_loss:,.2f}"
)

c.metric(
    "Target 1:2",
    f"₹{target:,.2f}"
)

st.caption(
    f"Data: {valid.index[-1]} | "
    "हा शेवटचा उपलब्ध भाव आहे."
)

# ---------- BUY / WAIT / AVOID ----------

if signal == "🟢 STRONG BUY":

    st.success(
        "🟢 STRONG BUY: Trend आणि Breakout अटी पूर्ण."
    )

elif signal == "🟢 BUY":

    st.success(
        "🟢 BUY: खरेदीच्या तांत्रिक अटी पूर्ण."
    )

elif signal == "🔴 AVOID":

    st.error(
        "🔴 AVOID: शेअरचा Trend कमजोर."
    )

else:

    st.warning(
        "🟡 WAIT: सध्या खरेदीच्या अटी पूर्ण नाहीत."
    )

st.write(
    f"RSI: {last['RSI']:.1f} | "
    f"ATR: ₹{atr:.2f}"
)

# ---------- Risk Calculator ----------

st.divider()

st.subheader("💰 Investment & Risk Calculator")

risk_budget = capital * risk_pct / 100

if price > 0 and risk_per_share > 0:

    affordable_qty = int(capital // price)

    risk_qty = int(
        risk_budget // risk_per_share
    )

    quantity = min(
        affordable_qty,
        risk_qty
    )

    investment = quantity * price

    planned_loss = (
        quantity * risk_per_share
    )

    planned_profit = (
        quantity * (target - price)
    )

    a, b = st.columns(2)

    a.metric(
        "Risk Budget",
        f"₹{risk_budget:,.2f}"
    )

    b.metric(
        "Shares",
        quantity
    )

    a, b = st.columns(2)

    a.metric(
        "Investment",
        f"₹{investment:,.2f}"
    )

    b.metric(
        "Stop-loss नुकसान",
        f"₹{planned_loss:,.2f}"
    )

    st.metric(
        "Target वर संभाव्य नफा",
        f"₹{planned_profit:,.2f}"
    )

    if quantity == 0:
        st.info(
            "या Risk Limit मध्ये एकही शेअर "
            "घेणे शक्य नाही."
        )

    st.caption(
        "Brokerage, taxes आणि slippage धरलेले नाहीत. "
        "प्रत्यक्ष नुकसान Risk Budget पेक्षा जास्त होऊ शकते."
    )

else:
    st.warning("Risk Calculation उपलब्ध नाही.")

# ---------- Price Chart ----------

st.divider()

st.subheader("📉 Price Chart")

chart_cols = [
    "Close", "Fast", "Slow"
]

if mode == "🔴 Intraday":
    chart_cols.append("VWAP")

chart = valid[chart_cols].tail(250).copy()

# Preserve actual timestamps for chart
chart = chart.apply(
    pd.to_numeric,
    errors="coerce"
)

st.line_chart(chart)

# ---------- Backtest ----------

st.divider()

st.subheader("📊 Historical Backtest")

bt = backtest(df, mode, cfg)

if bt:

    a, b, c = st.columns(3)

    a.metric(
        "Strategy Return",
        f"{bt['strategy']:.1f}%"
    )

    b.metric(
        "Buy & Hold",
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

    win_text = (
        f"{bt['win_rate']:.1f}%"
        if bt["win_rate"] is not None
        else "N/A"
    )

    b.metric(
        "Win Rate",
        win_text
    )

    pf = bt["profit_factor"]

    if pf is None:
        pf_text = "N/A"
    elif np.isinf(pf):
        pf_text = "No losses"
    else:
        pf_text = f"{pf:.2f}"

    c.metric(
        "Profit Factor",
        pf_text
    )

    st.line_chart(bt["equity"])

    st.caption(
        "Backtest मध्ये पुढील bar च्या Open वर entry, "
        "ATR stop/target आणि अंदाजे 0.15% entry/exit "
        "charges आहेत. Intraday मध्ये session-end exit "
        "धरला आहे. Slippage, taxes आणि market impact "
        "धरलेले नाहीत. हा simplified model आहे."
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

        progress.progress(
            (i + 1) / len(STOCKS)
        )

        try:

            data = load(
                s,
                cfg["period"],
                cfg["interval"]
            )

            if len(data) < cfg["min_bars"]:
                continue

            data = indicators(
                data, mode, cfg
            )

            clean = data.dropna(
                subset=required
            )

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
                "RSI": round(
                    float(row["RSI"]), 1
                ),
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

        result["_order"] = (
            result["Signal"].map(order)
        )

        result = result.sort_values(
            "_order"
        ).drop(columns="_order")

        st.dataframe(
            result,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Signal List निवडलेल्या Trading Mode नुसार "
            "शेवटच्या उपलब्ध डेटावर आधारित आहे."
        )

    else:

        st.info(
            "या Mode साठी Stock Data उपलब्ध नाही."
        )
        
# ==========================================
# PAPER TRADING SYSTEM
# ==========================================

st.divider()
st.header("💰 Paper Trading")

st.caption(
    "फक्त सरावासाठी. खरे पैसे वापरले जात नाहीत. "
    "Trades या browser session पुरते आहेत."
)

# ---------- Virtual Account ----------

if "paper_cash" not in st.session_state:
    st.session_state.paper_cash = 10000.0

if "paper_positions" not in st.session_state:
    st.session_state.paper_positions = {}

if "paper_history" not in st.session_state:
    st.session_state.paper_history = []

# ---------- Account Summary ----------

positions = st.session_state.paper_positions

current_key = f"{mode}|{symbol}"

position = positions.get(current_key)

cash = st.session_state.paper_cash

# Mark-to-market: selected stock uses latest available price.
# Other positions use their last recorded price.
market_value = 0.0

for key, pos in positions.items():

    if key == current_key:
        pos["last_price"] = price

    market_value += (
        pos["quantity"] * pos["last_price"]
    )

total_equity = cash + market_value

a, b, c = st.columns(3)

a.metric(
    "Virtual Cash",
    f"₹{cash:,.2f}"
)

b.metric(
    "Positions Value",
    f"₹{market_value:,.2f}"
)

c.metric(
    "Total Equity",
    f"₹{total_equity:,.2f}"
)

st.metric(
    "Total P/L",
    f"₹{total_equity - 10000:,.2f}"
)

# ---------- Paper Buy ----------

st.subheader("🟢 Paper Buy")

st.write(f"Stock: **{symbol}**")
st.write(f"Mode: **{mode}**")

st.write(
    f"शेवटचा उपलब्ध भाव: ₹{price:,.2f}"
)

st.caption(
    "खाली Entry Price स्वतः तपासून टाका. "
    "Yahoo Finance चा भाव live असेलच असे नाही."
)

buy_price = st.number_input(
    "Paper Entry Price ₹",
    min_value=0.01,
    value=float(round(max(price, 0.01), 2)),
    step=0.05,
    key="paper_buy_price"
)

buy_qty = st.number_input(
    "किती Shares खरेदी करायचे?",
    min_value=1,
    value=1,
    step=1,
    key="paper_buy_qty"
)

paper_sl = st.number_input(
    "Stop-loss ₹",
    min_value=0.0,
    value=float(round(stop_loss, 2)),
    key="paper_sl"
)

paper_target = st.number_input(
    "Target ₹",
    min_value=0.0,
    value=float(round(target, 2)),
    key="paper_target"
)

buy_cost = buy_price * buy_qty

st.write(
    f"एकूण Paper Buy Value: **₹{buy_cost:,.2f}**"
)

if st.button(
    "🟢 PAPER BUY",
    use_container_width=True,
    type="primary"
):

    if current_key in positions:

        st.warning(
            "या Stock आणि Mode मध्ये आधीच "
            "Position आहे. आधी ती बंद कर."
        )

    elif buy_cost > st.session_state.paper_cash:

        st.error(
            "Virtual Balance अपुरा आहे."
        )

    elif paper_sl >= buy_price or (
        paper_target > 0 and paper_target <= buy_price
    ):

        st.error(
            "Long Trade साठी Stop-loss Entry खाली "
            "आणि Target Entry वर असायला हवा."
        )

    else:

        st.session_state.paper_cash -= buy_cost

        positions[current_key] = {
            "symbol": symbol,
            "mode": mode,
            "quantity": int(buy_qty),
            "entry": float(buy_price),
            "last_price": float(buy_price),
            "stop_loss": float(paper_sl),
            "target": float(paper_target),
            "entry_time": str(pd.Timestamp.now())
        }

        st.success(
            f"✅ Paper Buy नोंदवला: "
            f"{buy_qty} {symbol} @ ₹{buy_price:.2f}"
        )

        st.rerun()

# ---------- Open Positions ----------

st.divider()
st.subheader("📊 Open Positions")

if positions:

    position_rows = []

    for key, pos in positions.items():

        pnl = (
            pos["last_price"] - pos["entry"]
        ) * pos["quantity"]

        position_rows.append({
            "Stock": pos["symbol"],
            "Mode": pos["mode"],
            "Qty": pos["quantity"],
            "Entry ₹": pos["entry"],
            "Last ₹": pos["last_price"],
            "Stop ₹": pos["stop_loss"],
            "Target ₹": pos["target"],
            "P/L ₹": round(pnl, 2)
        })

    st.dataframe(
        pd.DataFrame(position_rows),
        hide_index=True,
        use_container_width=True
    )

else:

    st.info("सध्या कोणतीही Paper Position नाही.")

# ---------- Paper Sell ----------

st.divider()
st.subheader("🔴 Paper Sell")

if positions:

    sell_key = st.selectbox(
        "बंद करायची Position निवडा",
        list(positions.keys()),
        format_func=lambda k: (
            f"{positions[k]['symbol']} | "
            f"{positions[k]['mode']}"
        )
    )

    sell_pos = positions[sell_key]

    sell_price = st.number_input(
        "Paper Exit Price ₹",
        min_value=0.01,
        value=float(
            round(max(sell_pos["last_price"], 0.01), 2)
        ),
        step=0.05,
        key="paper_sell_price"
    )

    sell_value = (
        sell_price * sell_pos["quantity"]
    )

    trade_pnl = (
        sell_price - sell_pos["entry"]
    ) * sell_pos["quantity"]

    st.metric(
        "या Trade चा अंदाजे P/L",
        f"₹{trade_pnl:,.2f}"
    )

    if st.button(
        "🔴 PAPER SELL",
        use_container_width=True
    ):

        st.session_state.paper_cash += sell_value

        st.session_state.paper_history.append({
            "Stock": sell_pos["symbol"],
            "Mode": sell_pos["mode"],
            "Qty": sell_pos["quantity"],
            "Entry ₹": sell_pos["entry"],
            "Exit ₹": float(sell_price),
            "P/L ₹": round(trade_pnl, 2),
            "Entry Time": sell_pos["entry_time"],
            "Exit Time": str(pd.Timestamp.now())
        })

        del positions[sell_key]

        st.success(
            f"✅ Paper Sell पूर्ण. "
            f"P/L: ₹{trade_pnl:,.2f}"
        )

        st.rerun()

else:

    st.info("Sell करण्यासाठी Position नाही.")

# ---------- Trade History ----------

st.divider()
st.subheader("📋 Paper Trade History")

history = st.session_state.paper_history

if history:

    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df,
        hide_index=True,
        use_container_width=True
    )

    completed = len(history_df)

    wins = int(
        (history_df["P/L ₹"] > 0).sum()
    )

    win_rate = wins / completed * 100

    realised_pnl = history_df["P/L ₹"].sum()

    a, b, c = st.columns(3)

    a.metric("Trades", completed)

    b.metric(
        "Win Rate",
        f"{win_rate:.1f}%"
    )

    c.metric(
        "Realised P/L",
        f"₹{realised_pnl:,.2f}"
    )

    st.download_button(
        "📥 Download Trade History CSV",
        data=history_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="paper_trades.csv",
        mime="text/csv",
        use_container_width=True
    )

else:

    st.info("अजून कोणताही Trade पूर्ण झालेला नाही.")

# ---------- Reset ----------

st.divider()

confirm_reset = st.checkbox(
    "मला Paper Account Reset करायचा आहे"
)

if st.button(
    "🔄 Reset Paper Account",
    disabled=not confirm_reset,
    use_container_width=True
):

    st.session_state.paper_cash = 10000.0
    st.session_state.paper_positions = {}
    st.session_state.paper_history = []

    st.rerun()

st.caption(
    "Paper Buy/Sell फक्त नोंदी आहेत. "
    "Stop-loss किंवा Target वर Auto Sell होत नाही. "
    "Brokerage, taxes आणि slippage धरलेले नाहीत. "
    "Session बंद झाल्यास नोंदी नष्ट होऊ शकतात."
)

# ==========================================
# PROFIT PROTECTION MODE
# ==========================================

st.divider()
st.header("🛡️ Profit Protection Mode")

st.caption(
    "Educational analysis only. "
    "No guaranteed profits or automatic orders."
)

# ---------- NIFTY 50 Trend ----------

st.subheader("📊 NIFTY 50 Market Trend")

@st.cache_data(ttl=900, show_spinner=False)
def load_nifty():
    data = yf.download(
        "^NSEI",
        period="1y",
        interval="1d",
        auto_adjust=True,
        multi_level_index=False,
        progress=False
    )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if data.empty or "Close" not in data:
        return pd.DataFrame()

    return data.dropna(subset=["Close"])

try:
    nifty = load_nifty()

    if len(nifty) >= 200:
        nifty["SMA50"] = nifty["Close"].rolling(50).mean()
        nifty["SMA200"] = nifty["Close"].rolling(200).mean()

        n = nifty.iloc[-1]

        nifty_bullish = (
            n["Close"] > n["SMA50"] and
            n["SMA50"] > n["SMA200"]
        )

        if nifty_bullish:
            st.success(
                "🟢 NIFTY Trend Positive"
            )
        else:
            st.warning(
                "🟡 NIFTY Trend Weak / Mixed"
            )

        st.metric(
            "NIFTY 50",
            f"{float(n['Close']):,.2f}"
        )

        st.caption(
            f"NIFTY Data: {nifty.index[-1]}"
        )

    else:
        st.info("NIFTY Trend साठी पुरेसा Data नाही.")

except Exception as e:
    st.warning(f"NIFTY Data Error: {e}")

# ---------- Trailing Stop Calculator ----------

st.divider()
st.subheader("🛑 Trailing Stop-loss Calculator")

entry = st.number_input(
    "Entry Price ₹",
    min_value=0.01,
    value=float(round(max(price, 0.01), 2)),
    key="protect_entry"
)

highest = st.number_input(
    "Entry नंतरचा Highest Price ₹",
    min_value=0.01,
    value=float(round(max(price, 0.01), 2)),
    key="protect_high"
)

initial_sl = st.number_input(
    "Initial Stop-loss ₹",
    min_value=0.0,
    value=float(round(stop_loss, 2)),
    key="protect_sl"
)

trail_pct = st.slider(
    "Trailing Stop %",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.5
)

if highest < entry:
    st.warning(
        "Highest Price हा Entry Price पेक्षा "
        "कमी नसावा."
    )
elif initial_sl >= entry:
    st.warning(
        "Long Trade साठी Initial Stop-loss "
        "Entry Price पेक्षा कमी असावा."
    )
else:
    trailing_sl = highest * (1 - trail_pct / 100)

    protected_sl = max(initial_sl, trailing_sl)

    st.metric(
        "🛡️ Suggested Trailing Stop",
        f"₹{protected_sl:,.2f}"
    )

    if protected_sl > entry:
        st.success(
            "✅ Stop-loss Entry पेक्षा वर आहे. "
            "व्यवहार खर्च वगळता नफा सुरक्षित "
            "करण्याची शक्यता आहे."
        )
    else:
        st.info(
            "Stop-loss अजून Entry पेक्षा वर नाही."
        )

    st.caption(
        "हा Calculator आहे. Stop-loss आपोआप "
        "Broker कडे Place किंवा Update होत नाही. "
        "Gap-down मध्ये Exit कमी भावाला होऊ शकतो."
    )

# ---------- Profit Protection ----------

st.divider()
st.subheader("💰 Profit Protection Calculator")

protect_qty = st.number_input(
    "Shares Quantity",
    min_value=1,
    value=1,
    step=1,
    key="protect_qty"
)

if highest >= entry and initial_sl < entry:

    current_pnl = (price - entry) * protect_qty

    stop_pnl = (
        protected_sl - entry
    ) * protect_qty

    a, b = st.columns(2)

    a.metric(
        "Current Paper P/L",
        f"₹{current_p
        
