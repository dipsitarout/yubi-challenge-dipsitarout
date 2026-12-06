"""Seeded synthetic market for an illiquid corporate bond universe.

Generative model (all spreads continuous-compounded, decimal):

    s_b(t) = base_r * (1 + stress(t) * m_r)          rating level + systemic stress
           + slope_r * log1p(tenor_b(t))             credit term structure
           + sector_k(t)                             sector random walk
           + issuer_i(t)                             issuer OU process with jumps
           + idio_b + liq_premium_b                  static bond effects

Trades arrive as Bernoulli(1 - exp(-lambda_b)) per day with heavy-tailed
lambda_b (most bonds are illiquid; some never trade). Prints carry
heteroskedastic microstructure noise, occasional fat-finger errors, and the
file deliberately contains a handful of malformed rows to exercise the
ingestion quarantine. The latent fair price is written to separate truth files
that the pipeline only uses for evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..conventions.daycount import DayCount
from ..curves.nss import nss_zero
from ..instruments.bond import RATING_SCALE, Bond
from ..pricing.cashflows import CashflowEngine
from ..pricing.valuation import PricingContext

SECTORS = ("NBFC", "Banking", "Infra", "Power", "Manufacturing", "RealEstate", "Microfinance", "PSU")
CURVE_TENORS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 30.0)
_RATINGS = RATING_SCALE[:10]  # AAA .. BBB-
_RATING_PROBS = np.array([14, 10, 14, 10, 10, 9, 8, 9, 8, 8], dtype=float)
_BASE_SPREAD = np.array([55, 80, 105, 135, 175, 215, 265, 335, 415, 510]) * 1e-4
_DAYCOUNTS = (DayCount.ACT_365F, DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360, DayCount.ACT_ACT_ISDA, DayCount.THIRTY_E_360)
_DC_PROBS = (0.5, 0.2, 0.15, 0.1, 0.05)
_FREQS = (1, 2, 4, 12, 0)
_FREQ_PROBS = (0.4, 0.3, 0.1, 0.07, 0.13)


@dataclass(frozen=True)
class SimConfig:
    seed: int = 42
    n_issuers: int = 160
    n_days: int = 260
    start: date = date(2024, 1, 1)
    trade_rate_scale: float = 1.0
    fat_finger_prob: float = 0.004
    stress_events: tuple[tuple[float, float], ...] = ((0.33, 0.25), (0.84, 0.70))  # (position in window, amplitude)
    inject_bad_rows: bool = True


def business_days(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _stress_path(n_days: int, events) -> np.ndarray:
    t = np.arange(n_days)
    s = np.zeros(n_days)
    for pos, amp in events:
        t0 = int(pos * n_days)
        s += np.where(t >= t0, amp * np.exp(-(t - t0) / 25.0), 0.0)
    return s


def generate(cfg: SimConfig = SimConfig()) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    dates = business_days(cfg.start, cfg.n_days)
    D = len(dates)
    stress = _stress_path(D, cfg.stress_events)

    # --- risk-free curve (true params) and noisy observations -------------------
    p = np.zeros((D, 6))
    p[0] = [0.071, -0.007, 0.008, 0.006, 1.5, 6.0]
    vol = np.array([0.0002, 0.0003, 0.0004, 0.0004])
    for t in range(1, D):
        p[t, :4] = p[t - 1, :4] + rng.normal(0, vol)
        p[t, 4:] = p[0, 4:]
    p[:, 0] -= 0.0015 * stress  # flight to quality
    tenors = np.array(CURVE_TENORS)
    obs = nss_zero(p, np.broadcast_to(tenors, (D, len(tenors)))) + rng.normal(0, 5e-5, (D, len(tenors)))
    curve_df = pd.DataFrame(
        {
            "date": np.repeat([d.isoformat() for d in dates], len(tenors)),
            "tenor": np.tile(tenors, D),
            "zero_yield": obs.ravel().round(7),
        }
    )

    # --- issuers and latent credit factors --------------------------------------
    n_iss = cfg.n_issuers
    iss_sector = rng.integers(0, len(SECTORS), n_iss)
    iss_rating = rng.choice(len(_RATINGS), n_iss, p=_RATING_PROBS / _RATING_PROBS.sum())
    theta, sd = 0.03, 0.0025
    step_sd = sd * np.sqrt(1 - (1 - theta) ** 2)
    iss_f = np.zeros((n_iss, D))
    iss_f[:, 0] = rng.normal(0, sd, n_iss)
    for t in range(1, D):
        jump = (rng.random(n_iss) < 0.002) * rng.normal(0, 0.006, n_iss)
        iss_f[:, t] = iss_f[:, t - 1] * (1 - theta) + rng.normal(0, step_sd, n_iss) + jump
    sec_load = rng.uniform(0.5, 1.5, len(SECTORS))
    sec_f = np.cumsum(rng.normal(0, 1e-4, (len(SECTORS), D)), axis=1) + 0.002 * sec_load[:, None] * stress[None, :]
    sec_prem = rng.normal(0, 0.003, len(SECTORS))

    # --- bond universe -----------------------------------------------------------
    rows, bonds = [], []
    liq, idio, b_iss = [], [], []
    for i in range(n_iss):
        for j in range(min(1 + rng.poisson(2.5), 8)):
            tenor0 = float(rng.choice([2, 3, 4, 5, 7, 10, 15]))
            age = int(rng.uniform(0, min(tenor0 * 365 - 30, 5 * 365)))
            issue = cfg.start - timedelta(days=age)
            maturity = issue + timedelta(days=int(round(tenor0 * 365.25)))
            freq = int(rng.choice(_FREQS, p=_FREQ_PROBS))
            r = iss_rating[i]
            if freq == 0 and rng.random() < 0.6:
                coupon = 0.0
            else:
                coupon = round((0.07 + _BASE_SPREAD[r] + rng.normal(0, 0.003)) / 0.0005) * 0.0005
            dc = _DAYCOUNTS[int(rng.choice(len(_DAYCOUNTS), p=_DC_PROBS))]
            exd = int(rng.choice([0, 7, 15], p=[0.8, 0.1, 0.1])) if freq else 0
            b = Bond(f"INE{i:03d}{j:02d}", f"ISS{i:03d}", SECTORS[iss_sector[i]], _RATINGS[r], issue, maturity,
                     float(coupon), freq, dc, 100.0, exd)
            bonds.append(b)
            liq.append(rng.beta(1.5, 3.0))
            idio.append(rng.normal(0, 0.0008))
            b_iss.append(i)
            rows.append({
                "bond_id": b.bond_id, "issuer_id": b.issuer_id, "sector": b.sector, "rating": b.rating,
                "issue_date": issue.isoformat(), "maturity": maturity.isoformat(), "coupon": b.coupon,
                "freq": freq, "day_count": dc.value, "face": 100.0, "ex_coupon_days": exd,
            })
    bonds_df = pd.DataFrame(rows)
    liq, idio, b_iss = np.array(liq), np.array(idio), np.array(b_iss)
    B = len(bonds)
    r_b = iss_rating[b_iss]
    k_b = iss_sector[b_iss]
    date_ord = np.array([d.toordinal() for d in dates])
    mat_ord = np.array([b.maturity.toordinal() for b in bonds])
    iss_ord = np.array([b.issue_date.toordinal() for b in bonds])
    tenor = np.maximum(mat_ord[:, None] - date_ord[None, :], 0) / 365.0
    m_r = 0.5 + 0.25 * r_b
    slope = 0.0008 * (1 + 0.15 * r_b)
    S = (
        _BASE_SPREAD[r_b][:, None] * (1 + stress[None, :] * m_r[:, None])
        + slope[:, None] * np.log1p(tenor)
        + sec_f[k_b] + sec_prem[k_b][:, None]
        + iss_f[b_iss]
        + (idio + 0.004 * (1 - liq))[:, None]
    )
    S = np.maximum(S, 5e-4)
    live = (date_ord[None, :] >= iss_ord[:, None]) & (date_ord[None, :] < mat_ord[:, None])

    # --- trades --------------------------------------------------------------------
    lam = np.exp(rng.normal(np.log(0.07), 1.0, B)) * (0.3 + 1.4 * liq) * cfg.trade_rate_scale
    lam[rng.random(B) < 0.05] = 0.0  # a slice of the universe never trades
    occurs = (rng.random((B, D)) < 1 - np.exp(-lam[:, None])) & live
    bi, di = np.nonzero(occurs)
    order = np.lexsort((bi, di))
    bi, di = bi[order], di[order]
    n_tr = len(bi)
    size = np.exp(rng.normal(np.log(5.0), 1.0, n_tr)).round(2)
    noise_sd = (3e-4 + 1.2e-3 * (1 - liq[bi])) * np.where(size < 1.0, 1.5, 1.0)
    s_true = S[bi, di]
    s_obs = s_true + rng.normal(0, 1, n_tr) * noise_sd

    engine = CashflowEngine(bonds)
    ctx = PricingContext.build(engine, p, bi, date_ord[di], di)
    true_clean = ctx.clean_from_spread(s_true)
    obs_clean = ctx.clean_from_spread(s_obs)
    ff = rng.random(n_tr) < cfg.fat_finger_prob
    obs_clean = obs_clean + ff * rng.choice([-1.0, 1.0], n_tr) * rng.uniform(2.0, 8.0, n_tr)
    trade_ids = np.array([f"T{k:07d}" for k in range(n_tr)])
    trades_df = pd.DataFrame({
        "trade_id": trade_ids,
        "date": [dates[d].isoformat() for d in di],
        "bond_id": [bonds[b].bond_id for b in bi],
        "clean_price": obs_clean.round(4),
        "size_cr": size,
    })
    truth_trades = pd.DataFrame({"trade_id": trade_ids, "true_clean_price": true_clean, "true_spread": s_true,
                                 "fat_finger": ff})

    if cfg.inject_bad_rows and n_tr > 10:
        bad = pd.DataFrame([
            {"trade_id": "BAD0001", "date": dates[-5].isoformat(), "bond_id": bonds[0].bond_id, "clean_price": -5.0, "size_cr": 1.0},
            {"trade_id": "BAD0002", "date": dates[-5].isoformat(), "bond_id": "INE_UNKNOWN", "clean_price": 99.0, "size_cr": 1.0},
            {"trade_id": "BAD0003", "date": dates[-4].isoformat(), "bond_id": bonds[1].bond_id, "clean_price": np.nan, "size_cr": 1.0},
            {"trade_id": trades_df.trade_id.iloc[3], "date": dates[-4].isoformat(), "bond_id": bonds[2].bond_id, "clean_price": 100.0, "size_cr": 1.0},
            {"trade_id": "BAD0005", "date": "2099-01-01", "bond_id": bonds[3].bond_id, "clean_price": 100.0, "size_cr": 1.0},
            {"trade_id": "BAD0006", "date": dates[-3].isoformat(), "bond_id": bonds[4].bond_id, "clean_price": 1e6, "size_cr": 1.0},
        ])
        trades_df = pd.concat([trades_df, bad], ignore_index=True)

    # --- snapshot truth as of the last date --------------------------------------
    last = D - 1
    alive = np.nonzero(live[:, last])[0]
    sctx = PricingContext.build(engine, p, alive, np.full(len(alive), date_ord[last]), np.full(len(alive), last))
    truth_snapshot = pd.DataFrame({
        "bond_id": [bonds[b].bond_id for b in alive],
        "true_clean_price": sctx.clean_from_spread(S[alive, last]),
        "true_spread": S[alive, last],
    })
    return {
        "bonds": bonds_df,
        "trades": trades_df,
        "govt_curve": curve_df,
        "truth_trades": truth_trades,
        "truth_snapshot": truth_snapshot,
    }


def write_dataset(frames: dict[str, pd.DataFrame], out_dir) -> None:
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(out / f"{name}.csv", index=False)
