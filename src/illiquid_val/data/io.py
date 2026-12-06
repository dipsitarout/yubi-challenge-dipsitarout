"""CSV ingestion with schema validation and a quarantine for bad records.

Bad term sheets or trade prints must never crash a valuation run, and must
never silently enter the model. Every rejected row is counted by reason in
``MarketData.quality``.
"""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..conventions.daycount import DayCount
from ..curves.nss import fit_nss
from ..instruments.bond import Bond, TermSheetError
from .market import MarketData
from .normalize import normalize_bonds, normalize_curve, normalize_trades

BOND_COLS = ("bond_id", "issuer_id", "sector", "rating", "issue_date", "maturity", "coupon", "freq", "day_count")
TRADE_COLS = ("trade_id", "date", "bond_id", "clean_price")
CURVE_COLS = ("date", "tenor", "zero_yield")


class SchemaError(ValueError):
    pass


def _require(df: pd.DataFrame, cols, name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}")


def _parse_date(x) -> date | None:
    try:
        return date.fromisoformat(str(x)[:10])
    except (TypeError, ValueError):
        return None


def parse_bonds(df: pd.DataFrame, rejects: Counter) -> list[Bond]:
    _require(df, BOND_COLS, "bonds")
    bonds, seen = [], set()
    for row in df.to_dict("records"):
        bid = str(row["bond_id"]).strip()
        if bid in seen:
            rejects["bond:duplicate_id"] += 1
            continue
        try:
            issue, mat = _parse_date(row["issue_date"]), _parse_date(row["maturity"])
            if issue is None or mat is None:
                raise TermSheetError("bad date")
            b = Bond(
                bond_id=bid,
                issuer_id=str(row["issuer_id"]),
                sector=str(row["sector"]),
                rating=str(row["rating"]).strip().upper(),
                issue_date=issue,
                maturity=mat,
                coupon=float(row["coupon"]),
                freq=int(row["freq"]),
                day_count=DayCount.parse(row["day_count"]),
                face=float(row.get("face", 100.0) if pd.notna(row.get("face", 100.0)) else 100.0),
                ex_coupon_days=int(row.get("ex_coupon_days", 0) if pd.notna(row.get("ex_coupon_days", 0)) else 0),
            )
        except (TermSheetError, ValueError, TypeError):
            rejects["bond:invalid_term_sheet"] += 1
            continue
        seen.add(bid)
        bonds.append(b)
    if not bonds:
        raise SchemaError("no valid bonds")
    return bonds


def fit_curves(curve: pd.DataFrame, dates: list[date]) -> np.ndarray:
    _require(curve, CURVE_COLS, "govt_curve")
    by_date = {d: g for d, g in curve.groupby(curve["date"].astype(str).str[:10])}
    params = np.zeros((len(dates), 6))
    last = None
    for k, d in enumerate(dates):
        g = by_date.get(d.isoformat())
        try:
            params[k] = fit_nss(g["tenor"].to_numpy(float), g["zero_yield"].to_numpy(float)) if g is not None else last
        except ValueError:
            params[k] = last  # too few points: carry the last good curve forward
        if params[k] is None:
            raise SchemaError(f"no usable risk-free curve on or before {d}")
        last = params[k]
    return params


def build_market(bonds_df, trades_df, curve_df, truth_trades=None, truth_snapshot=None) -> MarketData:
    rejects: Counter = Counter()
    norm_log: list[str] = []
    bonds_df = normalize_bonds(bonds_df, norm_log)
    trades_df = normalize_trades(trades_df, norm_log)
    curve_df = normalize_curve(curve_df, norm_log)
    bonds = parse_bonds(bonds_df, rejects)
    _require(trades_df, TRADE_COLS, "trades")
    _require(curve_df, CURVE_COLS, "govt_curve")
    curve_dates = sorted({d for d in (_parse_date(x) for x in curve_df["date"].unique()) if d is not None})
    if not curve_dates:
        raise SchemaError("govt_curve has no valid dates")
    dates = curve_dates
    day_of = {d: i for i, d in enumerate(dates)}
    bond_index = {b.bond_id: i for i, b in enumerate(bonds)}

    t = trades_df.copy()
    n_in = len(t)
    t["trade_id"] = t["trade_id"].astype(str)
    dup = t["trade_id"].duplicated(keep="first")
    rejects["trade:duplicate_id"] += int(dup.sum())
    t = t[~dup]
    t["clean_price"] = pd.to_numeric(t["clean_price"], errors="coerce")
    bad_px = ~np.isfinite(t["clean_price"]) | (t["clean_price"] <= 0)
    rejects["trade:non_positive_or_missing_price"] += int(bad_px.sum())
    t = t[~bad_px]
    t["bond_idx"] = t["bond_id"].astype(str).map(bond_index)
    unk = t["bond_idx"].isna()
    rejects["trade:unknown_bond"] += int(unk.sum())
    t = t[~unk]
    t["day_idx"] = t["date"].map(lambda x: day_of.get(_parse_date(x), -1))
    off = t["day_idx"] < 0
    rejects["trade:date_outside_curve_history"] += int(off.sum())
    t = t[~off]
    t["bond_idx"] = t["bond_idx"].astype(np.int64)
    t["day_idx"] = t["day_idx"].astype(np.int64)
    if "size_cr" not in t.columns:
        t["size_cr"] = np.nan
    t = t[["trade_id", "day_idx", "bond_idx", "clean_price", "size_cr"]].sort_values(["day_idx", "trade_id"]).reset_index(drop=True)

    params = fit_curves(curve_df, dates)
    market = MarketData(bonds, dates, params, t, truth_trades, truth_snapshot)

    # Trades outside the bond's life or with no feasible Z-spread are quarantined here.
    ctx = market.context(t["bond_idx"].to_numpy(), t["day_idx"].to_numpy())
    spread, ok = ctx.spread_from_clean(t["clean_price"].to_numpy())
    rejects["trade:outside_bond_life"] += int((~ctx.valid).sum())
    rejects["trade:no_feasible_spread"] += int((ctx.valid & ~ok).sum())
    t = t.assign(spread=spread)[ok].reset_index(drop=True)
    market.trades = t
    market.quality = {
        "bonds_loaded": len(bonds),
        "trades_in": int(n_in),
        "trades_accepted": int(len(t)),
        "rejections": {k: v for k, v in sorted(rejects.items()) if v},
        "normalizations": norm_log,
    }
    return market


def load_market(data_dir) -> MarketData:
    d = Path(data_dir)
    read = lambda n: pd.read_csv(d / f"{n}.csv") if (d / f"{n}.csv").exists() else None  # noqa: E731
    bonds, trades, curve = read("bonds"), read("trades"), read("govt_curve")
    if bonds is None or trades is None or curve is None:
        raise SchemaError(f"{d} must contain bonds.csv, trades.csv and govt_curve.csv")
    return build_market(bonds, trades, curve, read("truth_trades"), read("truth_snapshot"))
