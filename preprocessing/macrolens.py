"""Builds data/macrolens/macrolens_v1.jsonl from the files of the MacroLens benchmark
(Trirat et al., arXiv:2606.24950), which this release does not include.

Reads <benchmark-dir>/panel_train.parquet, panel_test.parquet and
scenario_forecast_ground_truth.parquet (the daily panel). Each sample is one event of an issuer
whose anchor date, the trading day before the event, is on or after 2025-03-01: the 63 closing
prices before the event, the next 252 closing prices as the target, a scenario from the event
type (Appendix C), and the historical context of the issuer on the anchor date. 1,000 events are
drawn, stratified by sector, market-cap quartile, and event type, with seed 42; utilities are
left out.

Usage (from the repository root)::
    python -m preprocessing.macrolens --benchmark-dir <MacroLens>/benchmark/daily
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "macrolens" / "macrolens_v1.jsonl"

ANCHOR_CUTOFF = pd.Timestamp("2025-03-01")
N_SAMPLES = 1000
LOOKBACK = 63
HORIZON = 252
SEED = 42
EXCLUDE_SECTORS = ("Utilities",)  # the Visan evaluation takes 20 samples from each other sector

TPL_GENERIC = (
    "If a {et} affects the {sector} sector over the forecast horizon, "
    "transmission to individual issuers can vary based on capital structure "
    "and operational exposure; we ask whether {ticker}'s price trajectory "
    "reflects the expected sensitivity."
)
TPL_HENRY = (
    "If a Henry Hub natural-gas spot-price shock develops over the forecast "
    "horizon, energy-cost pass-through could pressure margins for "
    "energy-sensitive issuers and shift demand for {ticker}'s sector "
    "({sector}); we ask whether {ticker}'s price trajectory tracks this "
    "disturbance."
)
TPL_MKT = (
    "If a broad-market drawdown materialises over the forecast horizon, "
    "risk-off rotation may compress multiples in the {sector} sector; we ask "
    "whether {ticker}'s trajectory leads, lags, or decouples from the broad "
    "market under such a regime."
)

# The fundamentals of the context, as (panel column, label, format); missing values are left out.
FUNDS = [
    ("derived_market_cap",    "market cap",     lambda v: f"${round(v / 1e6):,}M"),
    ("derived_pe",            "P/E",            lambda v: f"{v:.2f}"),
    ("derived_pb",            "P/B",            lambda v: f"{v:.2f}"),
    ("derived_ev_to_ebitda",  "EV/EBITDA",      lambda v: f"{v:.2f}"),
    ("derived_gross_margin",  "gross margin",   lambda v: f"{v*100:.1f}%"),
    ("derived_net_margin",    "net margin",     lambda v: f"{v*100:.1f}%"),
    ("derived_rev_growth_yoy","rev growth YoY", lambda v: f"{v*100:+.1f}%"),
    ("derived_debt_to_equity","D/E",            lambda v: f"{v:.2f}"),
    ("derived_beta",          "beta",           lambda v: f"{v:.2f}"),
]


def scenario_text(et: str, ticker: str, sector: str) -> str:
    if et == "henry_hub_shock":
        return TPL_HENRY.format(ticker=ticker, sector=sector)
    if et == "market_drawdown":
        return TPL_MKT.format(ticker=ticker, sector=sector)
    return TPL_GENERIC.format(et=et.replace("_", " "), sector=sector, ticker=ticker)


def null_placeholder(text: str) -> str:
    filler = "No scenario information is provided for this forecast. "
    n = len(text)
    return (filler * ((n // len(filler)) + 1))[:n]


def macro_bullet(row: pd.Series) -> str:
    return (
        f"Macro at lookback end: Fed Funds {row['fred_FEDFUNDS']:.2f}%, "
        f"2Y {row['fred_DGS2']:.2f}%, 10Y {row['fred_DGS10']:.2f}%, "
        f"VIX {row['fred_VIXCLS']:.1f}, "
        f"S&P 500 {round(row['fred_SP500']):,}, "
        f"NASDAQ {round(row['fred_NASDAQCOM']):,}, "
        f"WTI ${row['fred_DCOILWTICO']:.2f}/bbl, "
        f"Nat Gas ${row['fred_DHHNGSP']:.2f}/MMBtu, "
        f"USD index {row['fred_DTWEXBGS']:.2f}, "
        f"CPI {row['fred_CPIAUCSL']:.1f}."
    )


def fundamentals_bullet(row: pd.Series) -> str:
    parts = [f"{label} {fmt(row[col])}" for col, label, fmt in FUNDS if pd.notna(row.get(col))]
    return "Issuer fundamentals at lookback end: " + ", ".join(parts) + "."


def activity_bullet(row: pd.Series) -> str:
    return (
        f"Recent activity at lookback end: "
        f"8-K filings (last 30d) {int(row['filing_8k_count_30d'])}, "
        f"news articles (last 7d) {int(row['news_count_7d'])}."
    )


def gt_trend(history_last: float, gt_last: float) -> str:
    pct = (gt_last - history_last) / history_last
    if abs(pct) < 1e-9:
        return "unchanged"
    return "rise" if pct > 0 else "fall"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-dir", required=True, type=Path,
                    help="the folder with panel_train.parquet, panel_test.parquet and "
                         "scenario_forecast_ground_truth.parquet")
    BENCH = ap.parse_args().benchmark_dir

    panel = pd.concat([
        pd.read_parquet(BENCH / "panel_train.parquet"),
        pd.read_parquet(BENCH / "panel_test.parquet"),
    ], ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = (
        panel.drop_duplicates(subset=["ticker", "date"])
             .sort_values(["ticker", "date"])
             .reset_index(drop=True)
    )

    # Events whose anchor is on or after ANCHOR_CUTOFF and whose next HORIZON trading days are in
    # the test panel.
    test_dates = sorted(pd.unique(
        pd.read_parquet(BENCH / "panel_test.parquet", columns=["date"])["date"]
    ))
    anchor_min = next(pd.Timestamp(d) for d in test_dates if pd.Timestamp(d) >= ANCHOR_CUTOFF)
    min_event = next(pd.Timestamp(d) for d in test_dates if pd.Timestamp(d) > anchor_min)
    max_event = pd.Timestamp(test_dates[-(HORIZON + 1)])

    gt = pd.read_parquet(BENCH / "scenario_forecast_ground_truth.parquet")
    gt["event_date"] = pd.to_datetime(gt["event_date"])
    gt = gt.dropna(subset=["actual_return_pct"])
    gt = gt[(gt["event_date"] >= min_event) & (gt["event_date"] <= max_event)].copy()

    # The sector and market-cap quartile of each issuer, from its latest training-panel row.
    pt = pd.read_parquet(BENCH / "panel_train.parquet", columns=["ticker", "sector", "derived_market_cap"])
    latest = pt.groupby("ticker").tail(1)[["ticker", "sector", "derived_market_cap"]]
    latest["mcap_q"] = pd.qcut(
        latest["derived_market_cap"].clip(lower=1),
        4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop",
    ).astype(str)
    sector_map = dict(zip(latest["ticker"], latest["sector"]))
    mcap_map = dict(zip(latest["ticker"], latest["mcap_q"]))
    gt["sector"] = gt["ticker"].map(sector_map)
    gt["mcap_q"] = gt["ticker"].map(mcap_map)
    gt = gt.dropna(subset=["sector", "mcap_q"])
    if EXCLUDE_SECTORS:
        gt = gt[~gt["sector"].isin(EXCLUDE_SECTORS)].copy()

    rng = np.random.default_rng(SEED)
    gt["stratum"] = gt[["sector", "mcap_q", "event_type"]].astype(str).agg("|".join, axis=1)
    parts = []
    total = len(gt)
    for _, grp in gt.groupby("stratum"):
        q = min(len(grp), max(1, round(len(grp) * N_SAMPLES / total)))
        parts.append(grp.sample(n=q, random_state=int(rng.integers(0, 2**31 - 1))))
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) > N_SAMPLES:
        sampled = sampled.sample(n=N_SAMPLES, random_state=SEED).reset_index(drop=True)

    per_ticker = {
        tk: (grp["date"].to_numpy(), grp["close"].to_numpy(dtype=float))
        for tk, grp in panel.groupby("ticker", sort=False)
    }
    panel_idx = panel.set_index(["ticker", "date"])

    rows = []
    for _, s in sampled.iterrows():
        tk = s["ticker"]
        evt = pd.Timestamp(s["event_date"])
        dates, closes = per_ticker.get(tk, (None, None))
        if dates is None:
            continue
        i = int(np.searchsorted(dates, evt.to_datetime64()) - 1)  # the anchor, the day before the event
        if i < LOOKBACK - 1 or i + HORIZON >= len(dates):
            continue
        anchor = pd.Timestamp(dates[i])
        history = closes[i - LOOKBACK + 1 : i + 1].tolist()
        gt_future = closes[i + 1 : i + 1 + HORIZON].tolist()
        try:
            row = panel_idx.loc[(tk, anchor)]
        except KeyError:
            continue
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        sector = s["sector"]
        mcap_q = s["mcap_q"]
        et = s["event_type"]
        bullets = [
            f"Equity time series for {tk} in the {sector} sector (market-cap quartile {mcap_q}).",
            "Lookback covers 63 trading days of daily close prices.",
            macro_bullet(row),
            fundamentals_bullet(row),
            activity_bullet(row),
            "Forecast horizon: 252 trading days; price trajectory is the target.",
        ]
        st = scenario_text(et, tk, sector)
        rows.append({
            "sample_id": f"macrolens_{tk}_{anchor.strftime('%Y%m%d')}",
            "domain": sector,
            "task": "long_term",
            "history": history,
            "historical_context": bullets,
            "scenario": st,
            "scenario_text": st,
            "null_placeholder": null_placeholder(st),
            "gt_future": gt_future,
            "gt_horizon": HORIZON,
            "gt_trend": gt_trend(history[-1], gt_future[-1]),
            "metadata": {
                "ticker": tk,
                "anchor_date": anchor.strftime("%Y-%m-%d"),
                "event_type": et,
                "event_date": evt.strftime("%Y-%m-%d"),
                "actual_return_pct": float(s["actual_return_pct"]),
                "mcap_q": mcap_q,
                "lookback": LOOKBACK,
                "horizon": HORIZON,
                "granularity": "daily",
            },
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
