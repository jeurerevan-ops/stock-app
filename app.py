import streamlit as st
import yfinance as yf

st.title("Stock Signal")
symbol = st.text_input("NSE symbol", "RELIANCE").strip().upper()

df = yf.download(symbol + ".NS", period="1y", auto_adjust=True,
                 multi_level_index=False)

if len(df) < 50:
    st.error("Data मिळाला नाही, symbol तपासा")
    st.stop()

df["SMA20"] = df["Close"].rolling(20).mean()
df["SMA50"] = df["Close"].rolling(50).mean()

d = df["Close"].diff()
gain = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
loss = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
rsi = (100 - 100 / (1 + gain / loss)).iloc[-1]

last = df.iloc[-1]
if last.SMA20 < last.SMA50:
    signal = "AVOID / SELL zone"
elif rsi < 70:
    signal = "BUY zone"
else:
    signal = "WAIT"

st.metric("Last price", f"₹{last.Close:.2f}")
st.write(f"RSI: {rsi:.1f} | Signal: **{signal}** (untested)")
st.line_chart(df[["Close", "SMA20", "SMA50"]])
