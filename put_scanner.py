#!/usr/bin/env python3
"""put_scanner.py - scan a watchlist for cash-secured put candidates. (copy of project doc)"""

import argparse
import datetime as dt
import math
import sys
import time

import numpy as np
import pandas as pd
import yfinance as yf

SETTINGS = {
    "min_price": 10,
    "max_price": 1000,
    "min_market_cap": 10e9,
    "max_debt_to_equity": 150,
    "require_positive_fcf": True,
    "min_dte": 25,
    "max_dte": 50,
    "target_dte": 38,
    "target_delta": 0.25,
    "min_delta": 0.12,
    "max_delta": 0.32,
    "min_open_interest": 300,
    "max_spread_pct": 0.10,
    "min_annual_return": 0.08,
    "skip_earnings_before_expiry": False,
    "use_last_price": True,
    "max_last_trade_age_days": 4,
    "risk_free_rate": 0.04,
    "pause_between_tickers": 0.4,
}

DEFAULT_WATCHLIST = [
    "SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLV", "XLK", "XLP", "XLI",
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "AVGO", "ORCL", "CSCO", "QCOM",
    "JPM", "BAC", "WFC", "GS", "MS", "SCHW", "V", "MA", "AXP",
    "KO", "PEP", "PG", "CL", "KMB", "MDLZ", "GIS", "WMT", "COST", "TGT",
    "HD", "LOW", "MCD", "SBUX", "NKE", "DIS",
    "JNJ", "MRK", "PFE", "ABBV", "BMY", "UNH", "CVS", "MDT",
    "XOM", "CVX", "COP", "CAT", "DE", "UPS", "HON", "MMM",
    "T", "VZ", "CMCSA", "INTC", "AMD", "F", "GM",
]


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def put_delta(S, K, T, r, sigma):
    if not (S > 0 and K > 0 and T > 0 and sigma and sigma > 0):
        return float("nan")
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    return norm_cdf(d1) - 1.0


def put_price(S, K, T, r, sigma):
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)


def implied_vol(price, S, K, T, r):
    if not (price > 0 and S > 0 and K > 0 and T > 0):
        return float("nan")
    intrinsic = max(K * math.exp(-r * T) - S, 0.0)
    if price <= intrinsic:
        return float("nan")
    lo, hi = 0.01, 5.0
    if put_price(S, K, T, r, hi) < price:
        return float("nan")
    for _ in range(80):
        mid = (lo + hi) / 2
        if put_price(S, K, T, r, mid) > price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def realized_vol(hist):
    closes = hist["Close"].dropna().tail(253)
    if len(closes) < 60:
        return float("nan")
    rets = np.log(closes / closes.shift(1)).dropna()
    return float(rets.std() * math.sqrt(252))


def get_earnings_date(ticker):
    try:
        cal = ticker.calendar
    except Exception:
        return None
    raw = None
    if isinstance(cal, dict):
        raw = cal.get("Earnings Date")
    elif isinstance(cal, pd.DataFrame) and not cal.empty:
        try:
            raw = list(cal.loc["Earnings Date"].values)
        except Exception:
            raw = None
    if raw is None:
        return None
    if isinstance(raw, (list, tuple, np.ndarray)):
        raw = raw[0] if len(raw) else None
    if raw is None:
        return None
    try:
        return pd.Timestamp(raw).date()
    except Exception:
        return None


def pick_expiration(expirations, today, s):
    best = None
    for e in expirations:
        try:
            d = dt.datetime.strptime(e, "%Y-%m-%d").date()
        except ValueError:
            continue
        dte = (d - today).days
        if s["min_dte"] <= dte <= s["max_dte"]:
            gap = abs(dte - s["target_dte"])
            if best is None or gap < best[2]:
                best = (e, dte, gap)
    return (best[0], best[1]) if best else None


def scan_ticker(sym, s, today):
    t = yf.Ticker(sym)
    try:
        info = t.info or {}
    except Exception:
        info = {}

    hist = t.history(period="1y", auto_adjust=False)
    if hist is None or hist.empty:
        return None, "no price history"

    price = info.get("currentPrice") or info.get("regularMarketPrice") or float(hist["Close"].iloc[-1])
    is_etf = info.get("quoteType") == "ETF"

    if not (s["min_price"] <= price <= s["max_price"]):
        return None, f"price ${price:,.2f} outside range"

    mcap = info.get("marketCap")
    de = info.get("debtToEquity")
    fcf = info.get("freeCashflow")
    roe = info.get("returnOnEquity")
    margin = info.get("profitMargins")

    if not is_etf:
        if mcap is not None and mcap < s["min_market_cap"]:
            return None, f"market cap ${mcap/1e9:,.1f}B too small"
        if de is not None and de > s["max_debt_to_equity"]:
            return None, f"debt/equity {de/100:.2f}x too high"
        if s["require_positive_fcf"] and (fcf is None or fcf <= 0):
            return None, "free cash flow not positive"

    try:
        expirations = t.options
    except Exception:
        expirations = ()
    if not expirations:
        return None, "no listed options"

    picked = pick_expiration(expirations, today, s)
    if not picked:
        return None, f"no expiration {s['min_dte']}-{s['max_dte']} days out"
    exp, dte = picked
    T = dte / 365.0

    puts = t.option_chain(exp).puts.copy()
    puts = puts[puts["strike"] < price].copy()
    for c in ["bid", "ask", "lastPrice", "openInterest", "impliedVolatility"]:
        if c not in puts:
            puts[c] = 0.0
        puts[c] = pd.to_numeric(puts[c], errors="coerce").fillna(0.0)

    live = (puts["bid"] > 0) & (puts["ask"] > 0)
    fresh_last = puts["lastPrice"] > 0
    if s["max_last_trade_age_days"] is not None and "lastTradeDate" in puts:
        ltd = pd.to_datetime(puts["lastTradeDate"], errors="coerce", utc=True)
        age = (pd.Timestamp.now(tz="UTC") - ltd).dt.days
        fresh_last &= age.le(s["max_last_trade_age_days"]).fillna(False)

    if s["use_last_price"]:
        puts = puts[live | fresh_last].copy()
        live = live.loc[puts.index]
    else:
        puts = puts[live].copy()
        live = live.loc[puts.index]
    if puts.empty:
        return None, "no OTM puts with a live quote or a recent trade"

    puts["quote"] = np.where(live, "Bid/Ask", "Last")
    puts["mid"] = np.where(live, (puts["bid"] + puts["ask"]) / 2, puts["lastPrice"])
    puts["spread_pct"] = np.where(live, (puts["ask"] - puts["bid"]) / puts["mid"], np.nan)

    r = s["risk_free_rate"]
    puts["iv"] = [
        yiv if q == "Bid/Ask" and 0.01 < yiv < 5 else implied_vol(m, price, k, T, r)
        for q, yiv, m, k in zip(puts["quote"], puts["impliedVolatility"], puts["mid"], puts["strike"])
    ]
    puts["delta"] = [put_delta(price, k, T, r, iv) for k, iv in zip(puts["strike"], puts["iv"])]
    puts["abs_delta"] = -puts["delta"]

    spread_ok = (puts["quote"] == "Last") | (puts["spread_pct"] <= s["max_spread_pct"])
    ok = puts[
        puts["abs_delta"].between(s["min_delta"], s["max_delta"])
        & (puts["openInterest"] >= s["min_open_interest"])
        & spread_ok
    ]
    if ok.empty:
        return None, "no liquid put near target delta"

    row = ok.loc[(ok["abs_delta"] - s["target_delta"]).abs().idxmin()]

    strike = float(row["strike"])
    mid = float(row["mid"])
    ret = mid / strike
    ann = ret * 365 / dte
    if ann < s["min_annual_return"]:
        return None, f"premium too thin ({ann:.1%} annualized)"

    breakeven = strike - mid
    cushion = (price - breakeven) / price
    iv = float(row["iv"])
    hv = realized_vol(hist)
    iv_hv = iv / hv if hv and hv > 0 else float("nan")

    high52 = float(hist["High"].max())
    sma200 = float(hist["Close"].tail(200).mean())

    exp_date = dt.datetime.strptime(exp, "%Y-%m-%d").date()
    ed = get_earnings_date(t)
    earnings_flag = bool(ed and today <= ed <= exp_date)
    if earnings_flag and s["skip_earnings_before_expiry"]:
        return None, f"earnings {ed} before expiration"

    r = {
        "Ticker": sym,
        "Type": "ETF" if is_etf else "Stock",
        "Price": round(price, 2),
        "Expiry": exp,
        "DTE": dte,
        "Strike": strike,
        "Delta": round(float(row["delta"]), 2),
        "Quote": row["quote"],
        "Bid": float(row["bid"]),
        "Ask": float(row["ask"]),
        "Mid": round(mid, 2),
        "Premium $": round(mid * 100, 0),
        "Collateral $": round(strike * 100, 0),
        "Return": ret,
        "Annualized": ann,
        "Breakeven": round(breakeven, 2),
        "Cushion": cushion,
        "IV": iv,
        "HV 1y": hv,
        "IV/HV": iv_hv,
        "Open Int": int(row["openInterest"]),
        "Spread %": float(row["spread_pct"]),
        "Off 52w High": price / high52 - 1,
        "Above 200DMA": price > sma200,
        "Earnings Before Exp": earnings_flag,
        "Earnings Date": str(ed) if ed else "",
        "Mkt Cap $B": round(mcap / 1e9, 1) if mcap else None,
        "Debt/Equity": round(de / 100, 2) if de is not None else None,
        "ROE": roe,
        "Profit Margin": margin,
    }
    r["Score"] = score(r, fcf)
    return r, None


def clip01(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.0
    return max(0.0, min(1.0, x))


def score(r, fcf):
    pts = 0.0
    pts += clip01(r["Annualized"] / 0.30) * 35
    pts += clip01((r["IV/HV"] - 0.8) / 0.7) * 15
    pts += clip01(r["Cushion"] / 0.10) * 15
    if r["Type"] == "ETF":
        pts += 28
    else:
        if fcf and fcf > 0:
            pts += 8
        de = r["Debt/Equity"]
        if de is not None:
            pts += 9 if de <= 0.5 else 5 if de <= 1.0 else 2
        roe = r["ROE"]
        if roe is not None:
            pts += 9 if roe >= 0.15 else 5 if roe >= 0.08 else 0
        m = r["Profit Margin"]
        if m is not None:
            pts += 9 if m >= 0.15 else 5 if m >= 0.05 else 0
    if r["Earnings Before Exp"]:
        pts -= 10
    if not r["Above 200DMA"]:
        pts -= 5
    return round(max(0.0, min(100.0, pts)), 1)


PCT_COLS = ["Return", "Annualized", "Cushion", "IV", "HV 1y", "Spread %",
            "Off 52w High", "ROE", "Profit Margin"]

COLUMN_ORDER = [
    "Score", "Ticker", "Type", "Price", "Strike", "Expiry", "DTE", "Delta",
    "Quote", "Bid", "Ask", "Mid", "Premium $", "Collateral $", "Return", "Annualized",
    "Breakeven", "Cushion", "IV", "HV 1y", "IV/HV", "Open Int", "Spread %",
    "Off 52w High", "Above 200DMA", "Earnings Before Exp", "Earnings Date",
    "Mkt Cap $B", "Debt/Equity", "ROE", "Profit Margin",
]


def formatted(df):
    out = df.copy()
    for c in PCT_COLS:
        out[c] = out[c].map(lambda v: "" if v is None or pd.isna(v) else f"{v:.1%}")
    out["IV/HV"] = out["IV/HV"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    for c in ["Premium $", "Collateral $"]:
        out[c] = out[c].map(lambda v: f"${v:,.0f}")
    out["Above 200DMA"] = out["Above 200DMA"].map(lambda b: "Yes" if b else "No")
    out["Earnings Before Exp"] = out["Earnings Before Exp"].map(lambda b: "YES" if b else "")
    return out


def write_html(df, rejected, path, s, today):
    table = formatted(df).to_html(index=False, classes="scan", border=0, escape=True)
    rej_rows = "".join(f"<tr><td>{t}</td><td>{why}</td></tr>" for t, why in rejected)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Put Scan {today}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:24px;color:#222}}
h1{{font-size:22px;margin-bottom:4px}} .sub{{color:#666;font-size:13px;margin-bottom:16px}}
table{{border-collapse:collapse;font-size:12.5px;white-space:nowrap}}
th,td{{padding:5px 8px;border-bottom:1px solid #e5e5e5;text-align:right}}
th{{background:#f4f4f4;cursor:pointer;position:sticky;top:0}} th:hover{{background:#e8e8e8}}
td:nth-child(2),td:nth-child(3),th:nth-child(2),th:nth-child(3){{text-align:left}}
tr:hover td{{background:#fafaf0}} .wrap{{overflow-x:auto}}
details{{margin-top:24px;font-size:13px}} .rej td{{text-align:left}}
</style></head><body>
<h1>Cash-Secured Put Scan</h1>
<div class="sub">{today} &middot; target delta {s['target_delta']} &middot; {s['min_dte']}-{s['max_dte']} DTE &middot;
price ${s['min_price']}-${s['max_price']:g} &middot; click a column header to sort &middot;
Yahoo Finance data, ~15 min delayed. Rows marked <b>Last</b> are priced off the last trade, not a live quote; expect the real bid to differ at the open. Verify in your broker before trading.</div>
<div class="wrap">{table}</div>
<details><summary>{len(rejected)} tickers filtered out (and why)</summary>
<table class="rej">{rej_rows}</table></details>
<script>
document.querySelectorAll("table.scan th").forEach((th, i) => {{
  let asc = false;
  th.addEventListener("click", () => {{
    const tb = th.closest("table").tBodies[0];
    const rows = [...tb.rows];
    const val = r => {{
      const t = r.cells[i].innerText.replace(/[$,%]/g, "");
      const n = parseFloat(t); return isNaN(n) ? t : n;
    }};
    asc = !asc;
    rows.sort((a, b) => {{
      const x = val(a), y = val(b);
      return (x > y ? 1 : x < y ? -1 : 0) * (asc ? 1 : -1);
    }});
    rows.forEach(r => tb.appendChild(r));
  }});
}});
</script></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+")
    ap.add_argument("--file")
    ap.add_argument("--max-price", type=float)
    ap.add_argument("--min-price", type=float)
    ap.add_argument("--delta", type=float)
    ap.add_argument("--min-dte", type=int)
    ap.add_argument("--max-dte", type=int)
    ap.add_argument("--skip-earnings", action="store_true")
    ap.add_argument("--live-only", action="store_true")
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()

    s = dict(SETTINGS)
    if a.max_price is not None: s["max_price"] = a.max_price
    if a.min_price is not None: s["min_price"] = a.min_price
    if a.delta is not None:
        s["target_delta"] = a.delta
        s["min_delta"] = max(0.05, a.delta - 0.10)
        s["max_delta"] = a.delta + 0.07
    if a.min_dte is not None: s["min_dte"] = a.min_dte
    if a.max_dte is not None: s["max_dte"] = a.max_dte
    if a.min_dte is not None or a.max_dte is not None:
        s["target_dte"] = (s["min_dte"] + s["max_dte"]) // 2
    if a.skip_earnings: s["skip_earnings_before_expiry"] = True
    if a.live_only: s["use_last_price"] = False

    tickers = a.tickers or []
    if a.file:
        with open(a.file) as f:
            tickers += [ln.strip().upper() for ln in f if ln.strip() and not ln.startswith("#")]
    if not tickers:
        tickers = DEFAULT_WATCHLIST
    tickers = list(dict.fromkeys(t.upper() for t in tickers))

    today = dt.date.today()
    results, rejected = [], []
    print(f"Scanning {len(tickers)} tickers...\n")
    for i, sym in enumerate(tickers, 1):
        try:
            r, why = scan_ticker(sym, s, today)
        except Exception as e:
            r, why = None, f"error: {e.__class__.__name__}: {e}"
        if r:
            results.append(r)
            print(f"[{i:>3}/{len(tickers)}] {sym:<6} PASS  score {r['Score']:>5}  "
                  f"{r['Strike']:g}P {r['Expiry']}  {r['Annualized']:.1%}/yr  ({r['Quote']})")
        else:
            rejected.append((sym, why))
            print(f"[{i:>3}/{len(tickers)}] {sym:<6} --    {why}")
        time.sleep(s["pause_between_tickers"])

    if not results:
        print("\nNothing passed the filters.")
        return

    df = pd.DataFrame(results).sort_values("Score", ascending=False)[COLUMN_ORDER]
    stamp = today.isoformat()
    csv_path, html_path = f"put_scan_{stamp}.csv", f"put_scan_{stamp}.html"
    df.to_csv(csv_path, index=False)
    write_html(df, rejected, html_path, s, today)

    show = formatted(df)[["Score", "Ticker", "Price", "Strike", "Expiry", "DTE", "Delta",
                          "Mid", "Quote", "Annualized", "Cushion", "IV/HV", "Earnings Before Exp"]]
    print(f"\nTop {min(a.top, len(show))} of {len(show)} candidates:\n")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(show.head(a.top).to_string(index=False))
    print(f"\nSaved {csv_path} and {html_path}")


if __name__ == "__main__":
    main()
