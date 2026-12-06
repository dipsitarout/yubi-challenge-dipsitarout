"""Out-of-sample data in real-world shapes must load exactly like the canonical format."""

import pandas as pd
import pytest

from illiquid_val.data.io import build_market
from illiquid_val.data.normalize import normalize_rating, parse_tenor
from illiquid_val.data.synthetic import SimConfig, generate


@pytest.fixture(scope="module")
def frames():
    return generate(SimConfig(seed=9, n_issuers=25, n_days=80))


def _sig(m):
    return len(m.bonds), len(m.trades), round(float(m.trades.spread.sum()), 9)


FREQ_WORDS = {1: "Annual", 2: "Semi-Annual", 4: "Quarterly", 12: "Monthly", 0: "Zero"}
DC_WORDS = {"ACT/365F": "Actual/365", "ACT/ACT-ICMA": "Actual/Actual ICMA", "30/360": "30/360 US",
            "ACT/ACT-ISDA": "Actual/Actual", "30E/360": "30E/360"}


def _variants(f):
    b, t, c = f["bonds"], f["trades"], f["govt_curve"]
    ddmmm = lambda s: pd.to_datetime(s, errors="coerce").dt.strftime("%d-%b-%Y")  # noqa: E731
    return {
        "percent_units": (b.assign(coupon=b.coupon * 100), t, c.assign(zero_yield=c.zero_yield * 100)),
        "renamed_columns": (b.rename(columns={"bond_id": "ISIN", "issuer_id": "Issuer", "coupon": "Coupon Rate"}),
                            t.rename(columns={"bond_id": "ISIN", "clean_price": "Price", "date": "Trade Date"}),
                            c.rename(columns={"zero_yield": "Yield"})),
        "agency_ratings": (b.assign(rating="CRISIL " + b.rating + " (CE)"), t, c),
        "word_freq_daycount": (b.assign(freq=b.freq.map(FREQ_WORDS), day_count=b.day_count.map(DC_WORDS)), t, c),
        "dd_mmm_yyyy_dates": (b.assign(maturity=ddmmm(b.maturity), issue_date=ddmmm(b.issue_date)), t.assign(date=ddmmm(t.date)), c),
        "string_tenors": (b, t, c.assign(tenor=c.tenor.map(lambda x: f"{int(round(x * 12))}M" if x < 1 else f"{int(x)}Y"))),
    }


@pytest.mark.parametrize("name", ["percent_units", "renamed_columns", "agency_ratings", "word_freq_daycount",
                                  "dd_mmm_yyyy_dates", "string_tenors"])
def test_variant_loads_identically(frames, name):
    base = build_market(frames["bonds"], frames["trades"], frames["govt_curve"])
    b, t, c = _variants(frames)[name]
    m = build_market(b, t, c)
    assert _sig(m) == _sig(base)


@pytest.mark.parametrize("raw,expected", [("CRISIL AA+", "AA+"), ("ICRA A1+", "ICRA A1+"), ("IND AA-(CE)", "AA-"),
                                          ("CARE BBB", "BBB"), ("aaa", "AAA"), ("BWR B+", "B")])
def test_rating_normalisation(raw, expected):
    assert normalize_rating(raw) == expected


def test_tenor_parsing():
    assert parse_tenor("3M") == 0.25 and parse_tenor("10Y") == 10.0 and parse_tenor(2) == 2.0
    assert parse_tenor("abc") != parse_tenor("abc")  # NaN
