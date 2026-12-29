import os
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Signal", page_icon="📈")
st.title("Stock Signal")

# ---------- Stock निवड ----------
with st.form("search"):
    if os.path.exists("EQUITY_L.csv"):
        t = pd.read_csv("EQUITY_L.csv")
        names = dict(zip(t["SYMBOL"], t["NAME OF COMPANY"]))
        opts = list(names)
        symbol = st.selectbox("Stock निवडा", opts, index=opts.index("RELIANCE"),
                              format_func=lambda s: f"{s} - {names[s]}")
    else:
        symbol = st.text_input("Stock चं नाव (NSE)", "RELIANCE").strip().upper()
    st.form_submit_button("🔍 बघा", type="primary", use_container_width=True)

def load(s, period):
    x = yf.download(s + ".NS", period=period, auto_adjust=True,
                    multi_level_index=False)
    return x.dropna(subset=["Close"])

def calc_rsi(c):
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    return 100 - 100 / (1 + g / l)

# ---------- निवडलेला stock ----------
df = load(symbol, "1y")
if len(df) < 50:
    st.error("पुरेसा data मिळाला नाही")
else:
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    rsi = calc_rsi(df["Close"]).iloc[-1]
    last = df.iloc[-1]

    a, b = st.columns(2)
    a.metric(f"{symbol} ({df.index[-1]:%d-%m-%Y})", f"₹{last.Close:.2f}")
    b.metric("सरावासाठी stop-loss (5%)", f"₹{last.Close * 0.95:.2f}")

    if last.SMA20 < last.SMA50:
        st.error("🔴 AVOID: भावाचा कल सध्या खाली आहे")
    elif rsi < 70:
        st.success("🟢 BUY zone: भावाचा कल सध्या वर आहे")
    else:
        st.warning("🟡 WAIT: भाव खूप पटकन वाढलाय")

    st.caption(f"RSI: {rsi:.1f} | हा signal अजून तपासलेला नाही")
    st.line_chart(df[["Close", "SMA20", "SMA50"]])

# ---------- Signal list ----------
st.divider()
if st.button("📋 आजची signal list", use_container_width=True):
    rows = []
    for s in ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
              "SBIN", "ITC", "LT", "BHARTIARTL", "HINDUNILVR"]:
        c = load(s, "5y")["Close"]
        if len(c) < 100:
            continue
        buy = (c.rolling(20).mean() > c.rolling(50).mean()) & (calc_rsi(c) < 70)
        if not buy.iloc[-1]:
            continue
        pos = buy.astype(int).shift(1).fillna(0)
        net = c.pct_change().fillna(0) * pos - pos.diff().abs().fillna(0) * 0.0015
        rows.append({
            "Stock": s,
            "भाव": round(float(c.iloc[-1]), 2),
            "नियम %": round(float(((1 + net.iloc[51:]).prod() - 1) * 100), 1),
            "फक्त hold %": round(float((c.iloc[-1] / c.iloc[50] - 1) * 100), 1),
        })
    if rows:
        st.dataframe(rows, hide_index=True)
        st.caption("खरेदीचा सल्ला नाही. अंदाजे charges धरले आहेत, tax नाही.")
    else:
        st.info("आज या 10 पैकी एकही stock signal मध्ये नाही")
