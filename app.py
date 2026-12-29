import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Signal", page_icon="📈")
st.title("Stock Signal")

with st.form("search"):
    symbol = st.text_input("Stock चं नाव (NSE)", "RELIANCE").strip().upper()
    st.form_submit_button("🔍 बघा", type="primary", use_container_width=True)

df = yf.download(symbol + ".NS", period="1y", auto_adjust=True,
                 multi_level_index=False)
df = df.dropna(subset=["Close"])   # रिकामे भाव काढा

if len(df) < 50:
    st.error("Data मिळाला नाही, नाव तपासा")
    st.stop()

df["SMA20"] = df["Close"].rolling(20).mean()
df["SMA50"] = df["Close"].rolling(50).mean()

d = df["Close"].diff()
gain = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
loss = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
rsi = (100 - 100 / (1 + gain / loss)).iloc[-1]

last = df.iloc[-1]
st.metric(f"{symbol} भाव ({df.index[-1]:%d-%m-%Y})", f"₹{last.Close:.2f}")

if last.SMA20 < last.SMA50:
    st.error("🔴 AVOID: भावाचा कल सध्या खाली आहे")
elif rsi < 70:
    st.success("🟢 BUY zone: भावाचा कल सध्या वर आहे")
else:
    st.warning("🟡 WAIT: भाव खूप पटकन वाढलाय")

st.caption(f"RSI: {rsi:.1f} | हा signal अजून तपासलेला नाही")
st.line_chart(df[["Close", "SMA20", "SMA50"]])
