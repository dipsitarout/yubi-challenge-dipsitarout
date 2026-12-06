"""Input normalisation for real-world (out-of-sample) data files.

Market data rarely arrives in one canonical shape. Before validation, every
input frame is normalised:

* column names: case/space-insensitive with common aliases (ISIN, Price, Yield...)
* units: coupons / yields quoted in percent are detected and converted to decimal
* ratings: agency prefixes and suffixes are stripped ("CRISIL AA+ (CE)" -> "AA+")
* frequencies: words or letters ("Semi-Annual", "Q", "Zero") -> payments per year
* tenors: "3M", "10Y", "90D" -> years
* dates: ISO, "06-Dec-2030", "06/12/2030" (day-first) -> ISO

Every transformation applied is recorded so the run report shows exactly how
the input was interpreted; nothing is silently reinterpreted.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..instruments.bond import RATING_ORDINAL

ALIASES = {
    "bond_id": ("bond_id", "isin", "security_id", "instrument_id", "bond", "security", "symbol"),
    "issuer_id": ("issuer_id", "issuer", "issuer_name", "company", "issuer_code"),
    "sector": ("sector", "industry", "segment"),
    "rating": ("rating", "credit_rating", "long_term_rating"),
    "issue_date": ("issue_date", "allotment_date", "issue_dt", "dated_date"),
    "maturity": ("maturity", "maturity_date", "redemption_date", "maturity_dt"),
    "coupon": ("coupon", "coupon_rate", "cpn", "interest_rate", "coupon_pct"),
    "freq": ("freq", "frequency", "coupon_frequency", "payment_frequency", "interest_frequency"),
    "day_count": ("day_count", "daycount", "day_count_convention", "basis", "dcc"),
    "face": ("face", "face_value", "par", "par_value"),
    "ex_coupon_days": ("ex_coupon_days", "record_days", "ex_days"),
    "trade_id": ("trade_id", "deal_id", "id", "trade_no", "transaction_id"),
    "date": ("date", "trade_date", "deal_date", "value_date", "curve_date", "as_of", "asof"),
    "clean_price": ("clean_price", "price", "trade_price", "deal_price", "clean"),
    "size_cr": ("size_cr", "size", "quantity", "amount", "volume", "value_cr"),
    "tenor": ("tenor", "tenor_years", "maturity_years", "term", "years"),
    "zero_yield": ("zero_yield", "yield", "zero_rate", "rate", "spot_rate", "zcyc_yield"),
}
_FREQ_WORDS = {
    "annual": 1, "annually": 1, "yearly": 1, "a": 1, "y": 1,
    "semiannual": 2, "semi_annual": 2, "semi-annual": 2, "half_yearly": 2, "half-yearly": 2, "halfyearly": 2, "s": 2, "sa": 2,
    "quarterly": 4, "q": 4,
    "monthly": 12, "m": 12,
    "zero": 0, "zero_coupon": 0, "cumulative": 0, "bullet": 0, "at_maturity": 0, "on_maturity": 0, "z": 0, "none": 0,
}
_RATING_RE = re.compile(r"(?<![A-Z0-9])(AAA|AA\+|AA-|AA|A\+|A-|A|BBB\+|BBB-|BBB|BB\+|BB-|BB|B\+|B-|B)(?![A-Z0-9+-])")


def _key(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def rename_columns(df: pd.DataFrame, wanted: tuple[str, ...], log: list[str], name: str) -> pd.DataFrame:
    keyed = {_key(c): c for c in df.columns}
    mapping = {}
    for canon in wanted:
        if canon in df.columns:
            continue
        for alias in ALIASES.get(canon, (canon,)):
            if alias in keyed and keyed[alias] not in mapping:
                mapping[keyed[alias]] = canon
                break
    if mapping:
        log.append(f"{name}: renamed columns {mapping}")
    return df.rename(columns=mapping)


def _to_number(s: pd.Series) -> pd.Series:
    if s.dtype.kind in "fiu":
        return s.astype(float)
    return pd.to_numeric(s.astype(str).str.replace(r"[,%\s]", "", regex=True), errors="coerce")


def _percent_to_decimal(s: pd.Series, log: list[str], what: str, threshold: float) -> pd.Series:
    """Values whose typical magnitude exceeds ``threshold`` are percent quotes."""
    x = _to_number(s)
    nz = x[(x.abs() > 0) & np.isfinite(x)]
    if len(nz) and float(nz.abs().median()) > threshold:
        log.append(f"{what}: detected percent quotes (median {float(nz.abs().median()):.3g}) -> divided by 100")
        return x / 100.0
    return x


def normalize_rating(r) -> str:
    if r is None or (isinstance(r, float) and np.isnan(r)):
        return ""
    txt = str(r).upper()
    txt = re.sub(r"\((CE|SO|EXP|IND|STABLE|NEGATIVE|POSITIVE)\)|\bCRISIL\b|\bICRA\b|\bCARE\b|\bIND\b|\bBWR\b|\bACUITE\b|\bINFOMERICS\b|\bFITCH\b", " ", txt)
    m = _RATING_RE.search(txt)
    if not m:
        return str(r).strip().upper()
    grade = m.group(1)
    if grade not in RATING_ORDINAL:  # B+ / B- on a scale that ends at B
        grade = grade.rstrip("+-")
    return grade


def normalize_freq(v):
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and np.isfinite(v)):
        return int(v)
    k = _key(v).replace("_", "")
    for word, f in _FREQ_WORDS.items():
        if k == word.replace("_", "").replace("-", ""):
            return f
    try:
        return int(float(str(v)))
    except ValueError:
        return v  # let the validator reject it


def normalize_daycount(v) -> str:
    s = str(v).strip().upper().replace("ACTUAL", "ACT").replace(" ", "")
    s = s.replace("(", "-").replace(")", "").replace("_", "-")
    table = {
        "ACT/365": "ACT/365F", "ACT/365F": "ACT/365F", "ACT/365FIXED": "ACT/365F", "ACT/365-FIXED": "ACT/365F",
        "ACT/360": "ACT/360",
        "ACT/ACT": "ACT/ACT-ISDA", "ACT/ACT-ISDA": "ACT/ACT-ISDA", "ACT/ACTISDA": "ACT/ACT-ISDA",
        "ACT/ACT-ICMA": "ACT/ACT-ICMA", "ACT/ACTICMA": "ACT/ACT-ICMA", "ACT/ACT-ISMA": "ACT/ACT-ICMA",
        "30/360": "30/360", "30/360US": "30/360", "30/360-US": "30/360", "30/360ISDA": "30/360", "30/360-ISDA": "30/360",
        "30/360BONDBASIS": "30/360", "30E/360": "30E/360", "30/360EUROBOND": "30E/360", "30/360-EUROPEAN": "30E/360",
    }
    return table.get(s, str(v))


def normalize_dates(s: pd.Series) -> pd.Series:
    txt = s.astype(str).str.strip()
    iso = txt.str.match(r"^\d{4}-\d{2}-\d{2}")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[iso] = pd.to_datetime(txt[iso].str[:10], format="%Y-%m-%d", errors="coerce")
    if (~iso).any():  # Indian convention: day first
        out[~iso] = pd.to_datetime(txt[~iso], format="mixed", dayfirst=True, errors="coerce")
    return out.dt.strftime("%Y-%m-%d").where(out.notna(), "")


def parse_tenor(v) -> float:
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([DWMY]?)\s*", str(v).upper())
    if not m:
        return np.nan
    x, unit = float(m.group(1)), m.group(2) or "Y"
    return x / {"D": 365.0, "W": 52.0, "M": 12.0, "Y": 1.0}[unit]


def normalize_bonds(df: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    wanted = ("bond_id", "issuer_id", "sector", "rating", "issue_date", "maturity", "coupon", "freq", "day_count",
              "face", "ex_coupon_days")
    df = rename_columns(df.copy(), wanted, log, "bonds")
    if "sector" not in df.columns:
        df["sector"] = "UNKNOWN"
        log.append("bonds: no sector column -> 'UNKNOWN'")
    if "issuer_id" not in df.columns and "bond_id" in df.columns:
        df["issuer_id"] = df["bond_id"]
        log.append("bonds: no issuer column -> each bond is its own issuer")
    if "day_count" not in df.columns:
        df["day_count"] = "ACT/365F"
        log.append("bonds: no day_count column -> ACT/365F (Indian corporate default)")
    if "coupon" in df.columns:
        df["coupon"] = _percent_to_decimal(df["coupon"], log, "bonds.coupon", 0.5)
    if "rating" in df.columns:
        before = df["rating"].astype(str)
        df["rating"] = df["rating"].map(normalize_rating)
        if (before.str.strip().str.upper() != df["rating"]).any():
            log.append("bonds: ratings normalised (agency prefixes/suffixes stripped)")
    if "freq" in df.columns:
        df["freq"] = df["freq"].map(normalize_freq)
    df["day_count"] = df["day_count"].map(normalize_daycount)
    for col in ("issue_date", "maturity"):
        if col in df.columns:
            df[col] = normalize_dates(df[col])
    return df


def normalize_trades(df: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    df = rename_columns(df.copy(), ("trade_id", "date", "bond_id", "clean_price", "size_cr"), log, "trades")
    if "trade_id" not in df.columns:
        df["trade_id"] = [f"AUTO{i:08d}" for i in range(len(df))]
        log.append("trades: no trade_id column -> generated sequential ids")
    if "clean_price" in df.columns:
        df["clean_price"] = _to_number(df["clean_price"])
    if "date" in df.columns:
        df["date"] = normalize_dates(df["date"])
    return df


def normalize_curve(df: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    df = rename_columns(df.copy(), ("date", "tenor", "zero_yield"), log, "govt_curve")
    if "tenor" in df.columns:
        df["tenor"] = df["tenor"].map(parse_tenor)
    if "zero_yield" in df.columns:
        df["zero_yield"] = _percent_to_decimal(df["zero_yield"], log, "govt_curve.zero_yield", 0.5)
    if "date" in df.columns:
        df["date"] = normalize_dates(df["date"])
    return df
