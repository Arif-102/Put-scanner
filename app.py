"""
Put Scanner app - a point-and-click front end for put_scanner.py.
Start it with "Run Put Scanner.bat" (or: python -m streamlit run app.py).
"""

import datetime as dt
import time

import pandas as pd
import streamlit as st

import put_scanner as ps

st.set_page_config(page_title="Put Scanner", page_icon="📉", layout="wide")

WATCHLIST_FILE = "watchlist.txt"


def load_watchlist():
    try:
        with open(WATCHLIST_FILE, encoding="utf-8") as f:
            text = f.read().strip()
            if text:
                return text
    except FileNotFoundError:
        pass
    return " ".join(ps.DEFAULT_WATCHLIST)


def parse_tickers(text):
    raw = text.replace(",", " ").replace("\n", " ").split()
    return list(dict.fromkeys(t.strip().upper() for t in raw if t.strip()))


# --------------------------------------------------------------------------
# Sidebar: settings
# --------------------------------------------------------------------------
d = ps.SETTINGS
with st.sidebar:
    st.header("Settings")

    st.subheader("Share price")
    c1, c2 = st.columns(2)
    min_price = c1.number_input("Min $", 1.0, 5000.0, float(d["min_price"]), step=5.0)
    max_price = c2.number_input("Max $", 1.0, 5000.0, 60.0, step=5.0)
    st.caption(f"1 contract at ${max_price:,.0f} = ${max_price * 100:,.0f} collateral")

    st.subheader("Option")
    delta = st.slider("Target delta", 0.10, 0.40, float(d["target_delta"]), 0.01,
                      help="Lower = further out of the money, safer, less premium.")
    dte = st.slider("Days to expiration", 7, 90, (d["min_dte"], d["max_dte"]))
    min_ann = st.slider("Min annualized return %", 0, 40, int(d["min_annual_return"] * 100))

    st.subheader("Liquidity")
    min_oi = st.number_input("Min open interest", 0, 100000, d["min_open_interest"], step=100)
    max_spread = st.slider("Max bid/ask spread %", 2, 30, int(d["max_spread_pct"] * 100))

    st.subheader("Quality (stocks only)")
    min_cap = st.number_input("Min market cap ($B)", 0.0, 5000.0, d["min_market_cap"] / 1e9, step=1.0)
    max_de = st.number_input("Max debt/equity (x)", 0.0, 20.0, d["max_debt_to_equity"] / 100, step=0.1)
    need_fcf = st.checkbox("Require positive free cash flow", d["require_positive_fcf"])

    st.subheader("Filters")
    skip_earn = st.checkbox("Drop stocks with earnings before expiration", False)
    hide_downtrend = st.checkbox("Hide stocks below their 200-day average", False)
    live_only = st.checkbox("Live quotes only (no after-hours last-trade prices)", False)

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
st.title("📉 Cash-Secured Put Scanner")
st.caption("Yahoo Finance data, about 15 minutes delayed. A screening tool, not advice. "
           "Confirm prices in your broker before you trade.")

with st.expander("Watchlist", expanded=False):
    wl_text = st.text_area("Tickers (spaces, commas or one per line)", load_watchlist(), height=140)
    b1, b2 = st.columns([1, 5])
    if b1.button("Save watchlist"):
        with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
            f.write(wl_text)
        st.success("Saved. It will load automatically next time.")
    if b2.button("Reset to default list"):
        with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
            f.write(" ".join(ps.DEFAULT_WATCHLIST))
        st.rerun()

tickers = parse_tickers(wl_text)
run = st.button(f"▶ Run Scan ({len(tickers)} tickers)", type="primary", width="stretch")

if run:
    s = dict(ps.SETTINGS)
    s.update({
        "min_price": min_price,
        "max_price": max_price,
        "target_delta": delta,
        "min_delta": max(0.05, delta - 0.10),
        "max_delta": delta + 0.07,
        "min_dte": dte[0],
        "max_dte": dte[1],
        "target_dte": (dte[0] + dte[1]) // 2,
        "min_annual_return": min_ann / 100,
        "min_open_interest": min_oi,
        "max_spread_pct": max_spread / 100,
        "min_market_cap": min_cap * 1e9,
        "max_debt_to_equity": max_de * 100,
        "require_positive_fcf": need_fcf,
        "skip_earnings_before_expiry": skip_earn,
        "use_last_price": not live_only,
    })

    today = dt.date.today()
    results, rejected = [], []
    bar = st.progress(0.0, text="Starting...")
    for i, sym in enumerate(tickers, 1):
        bar.progress(i / len(tickers), text=f"Scanning {sym} ({i}/{len(tickers)})")
        try:
            r, why = ps.scan_ticker(sym, s, today)
        except Exception as e:
            r, why = None, f"error: {e.__class__.__name__}: {e}"
        if r:
            results.append(r)
        else:
            rejected.append((sym, why))
        time.sleep(s["pause_between_tickers"])
    bar.empty()

    st.session_state["results"] = results
    st.session_state["rejected"] = rejected
    st.session_state["scanned_at"] = dt.datetime.now().strftime("%b %d, %Y %I:%M %p")

# --------------------------------------------------------------------------
# Results (kept on screen until the next scan)
# --------------------------------------------------------------------------
if "results" in st.session_state:
    results = st.session_state["results"]
    rejected = st.session_state["rejected"]

    if not results:
        st.warning("Nothing passed the filters. Try a higher max price, a lower minimum "
                   "return, or a lower minimum open interest.")
    else:
        df = pd.DataFrame(results).sort_values("Score", ascending=False)[ps.COLUMN_ORDER]
        if hide_downtrend:
            df = df[df["Above 200DMA"]]

        st.subheader(f"{len(df)} candidates  ·  scanned {st.session_state['scanned_at']}")
        if (df["Quote"] == "Last").any():
            st.info("Rows with Quote = **Last** are priced off the last trade, not a live "
                    "bid/ask. Expect the real price to differ at the open.")

        view = df.copy()
        for c in ps.PCT_COLS:
            view[c] = view[c] * 100

        pct = st.column_config.NumberColumn(format="%.1f%%")
        money = st.column_config.NumberColumn(format="$%.2f")
        st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            column_config={
                "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                "Price": money, "Strike": money, "Bid": money, "Ask": money, "Mid": money,
                "Breakeven": money,
                "Premium $": st.column_config.NumberColumn(format="$%d"),
                "Collateral $": st.column_config.NumberColumn(format="$%d"),
                "IV/HV": st.column_config.NumberColumn(format="%.2f"),
                "Mkt Cap $B": st.column_config.NumberColumn(format="$%.1fB"),
                "Debt/Equity": st.column_config.NumberColumn(format="%.2fx"),
                **{c: pct for c in ps.PCT_COLS},
            },
        )

        st.download_button(
            "Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"put_scan_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
        )

        with st.expander("How the score works"):
            st.markdown(
                "- **Premium** up to 35 pts (maxes at 30% annualized)\n"
                "- **IV vs. realized volatility** up to 15 pts (options priced rich)\n"
                "- **Cushion** to breakeven up to 15 pts (maxes at 10%)\n"
                "- **Quality** up to 35 pts (free cash flow, debt, ROE, margin; ETFs get 28)\n"
                "- **Minus 10** if earnings land before expiration, **minus 5** if below the 200-day average"
            )

    with st.expander(f"{len(rejected)} tickers filtered out (and why)"):
        st.dataframe(pd.DataFrame(rejected, columns=["Ticker", "Reason"]),
                     hide_index=True, width="stretch")
else:
    st.info("Set your filters on the left, then click **Run Scan**.")
