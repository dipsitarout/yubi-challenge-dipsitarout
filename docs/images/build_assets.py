"""Build the README/doc visuals from a real run's outputs (no hand-entered numbers).

Usage (from the repo root, after `python -m illiquid_val run --out out`):
    python docs/images/build_assets.py out

Writes SVGs next to this file. Every number is read from out/metrics.json and
out/valuations_asof.csv; the dashboard shows a real bond from the valuation file.
"""
from __future__ import annotations

import csv
import html
import json
import sys
from pathlib import Path

NAVY, INK, INK2, GRID, SOFT = "#0f2a4a", "#1b2733", "#5f6b7a", "#e3e7ec", "#f3f5f8"
BLUE, GREEN, AMBER, RED, ORANGE, AQUA = "#257de0", "#0aac23", "#fbb315", "#dc3c3d", "#f47230", "#00b894"
FONT = "font-family=\"Segoe UI, Helvetica, Arial, sans-serif\""
HERE = Path(__file__).resolve().parent


def esc(s) -> str:
    return html.escape(str(s))


def svg(w, h, body) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" {FONT}>'
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>{body}</svg>')


def text(x, y, s, size=13, color=INK, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{esc(s)}</text>'


# ----------------------------------------------------------------------------- architecture
def architecture() -> str:
    W = 1200
    layers = [
        ("INPUT", "Input layer", "data/", ["Bond master data", "Historical trade prints", "Government yield curve"], "in"),
        ("PROCESS", "Data processing", "data/  curves/  pricing/",
         ["Validate and normalise", "Quarantine invalid rows", "Nelson-Siegel-Svensson fit", "Z-spread solver"], "std"),
        ("FEATURES", "Point-in-time features", "features/",
         ["Fat-finger filter (hold, confirm)", "Peer model: rating x sector x maturity", "Bond and issuer premium memory"], "std"),
        ("MODEL", "Machine learning", "models/",
         ["Quantile GBMs: q05 / q50 / q95", "Liquidity and staleness adjustment", "Predicted spread quantiles"], "key"),
        ("UNCERTAINTY", "Uncertainty engine", "uncertainty/",
         ["Mondrian conformal calibration", "Groups: liquidity tier x rating band", "Daily online quantile correction"], "key"),
        ("OUTPUT", "Valuation output", "evaluation/  pipeline.py",
         ["Fair price, yield, spread", "80 / 90 / 95% prediction intervals", "Spread decomposition, grade A-D",
          "Stress tests, HTML report"], "out"),
    ]
    row_h, gap, top, left = 74, 30, 70, 210
    H = top + len(layers) * (row_h + gap) + 20
    parts = [text(30, 38, "System architecture", 20, NAVY, 700),
             text(W - 30, 38, "Every stage only sees data from before the valuation day", 13, INK2, 400, "end")]
    for i, (tag, name, mod, boxes, kind) in enumerate(layers):
        y = top + i * (row_h + gap)
        parts.append(f'<rect x="20" y="{y}" width="{W - 40}" height="{row_h}" rx="6" fill="{SOFT}" stroke="{GRID}"/>')
        parts.append(f'<rect x="20" y="{y}" width="176" height="{row_h}" rx="6" fill="{NAVY}"/>')
        parts.append(text(34, y + 32, name, 15, "#ffffff", 650))
        parts.append(text(34, y + 54, mod, 12, "#b9c6d6", 400))
        n = len(boxes)
        bw = (W - left - 40 - (n - 1) * 14) / n
        for j, b in enumerate(boxes):
            x = left + j * (bw + 14)
            fill, stroke, col = {"in": ("#ffffff", "#9aa7b6", INK), "std": ("#ffffff", NAVY, INK),
                                 "key": ("#e8f1fc", BLUE, NAVY), "out": (NAVY, NAVY, "#ffffff")}[kind]
            parts.append(f'<rect x="{x:.1f}" y="{y + 14}" width="{bw:.1f}" height="{row_h - 28}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
            parts.append(text(x + bw / 2, y + row_h / 2 + 5, b, 13, col, 500, "middle"))
        if i < len(layers) - 1:
            cx, y0, y1 = left + (W - left - 40) / 2, y + row_h + 3, y + row_h + gap - 3
            parts.append(f'<line x1="{cx}" y1="{y0}" x2="{cx}" y2="{y1 - 7}" stroke="{INK2}" stroke-width="2"/>')
            parts.append(f'<path d="M{cx - 6},{y1 - 9} L{cx + 6},{y1 - 9} L{cx},{y1} Z" fill="{INK2}"/>')
    return svg(W, H, "".join(parts))


# ----------------------------------------------------------------------------- charts
def bar_chart(title, subtitle, groups, series, ymax, yfmt, ref=None, note=None, W=900, H=420, legend=True):
    """groups: x labels; series: [(name, color, [values])]."""
    ml, mr, mt, mb = 70, 24, 78, 86
    pw, ph = W - ml - mr, H - mt - mb
    parts = [text(ml, 32, title, 18, NAVY, 700), text(ml, 54, subtitle, 13, INK2)]
    ticks = 5
    for k in range(ticks + 1):
        v = ymax * k / ticks
        y = mt + ph - v / ymax * ph
        parts.append(f'<line x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        parts.append(text(ml - 8, y + 4, yfmt(v), 12, INK2, 400, "end"))
    gw = pw / len(groups)
    bw = gw * 0.72 / len(series)
    for gi, g in enumerate(groups):
        cx = ml + gw * gi + gw / 2
        parts.append(text(cx, mt + ph + 22, g, 13, INK, 600, "middle"))
        for si, (name, color, vals) in enumerate(series):
            v = vals[gi]
            x = cx - len(series) * bw / 2 + si * bw + 2
            h = v / ymax * ph
            y = mt + ph - h
            r = 4
            parts.append(f'<path d="M{x:.1f},{mt + ph} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + bw - 4 - r:.1f} '
                         f'Q{x + bw - 4:.1f},{y:.1f} {x + bw - 4:.1f},{y + r:.1f} V{mt + ph} Z" fill="{color}"><title>{esc(name)}: {esc(yfmt(v, True))}</title></path>')
            parts.append(text(x + (bw - 4) / 2, y - 6, yfmt(v, True), 12, INK, 600, "middle"))
    if ref:
        for gi, rv in enumerate(ref):
            cx = ml + gw * gi + gw / 2
            y = mt + ph - rv / ymax * ph
            parts.append(f'<line x1="{cx - gw * 0.42:.1f}" x2="{cx + gw * 0.42:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{NAVY}" stroke-width="2" stroke-dasharray="6 4"/>')
    parts.append(f'<line x1="{ml}" x2="{W - mr}" y1="{mt + ph}" y2="{mt + ph}" stroke="#9aa7b6"/>')
    lx = ml
    ly = H - 22
    if not legend:
        return svg(W, H, "".join(parts))
    items = [(n, c, "box") for n, c, _ in series] + ([("Stated target", NAVY, "dash")] if ref else [])
    for name, color, kind in items:
        if kind == "dash":
            parts.append(f'<line x1="{lx}" x2="{lx + 20}" y1="{ly - 4}" y2="{ly - 4}" stroke="{color}" stroke-width="2" stroke-dasharray="6 4"/>')
        else:
            parts.append(f'<rect x="{lx}" y="{ly - 11}" width="14" height="12" rx="2" fill="{color}"/>')
        parts.append(text(lx + 26, ly, name, 12.5, INK))
        lx += 44 + 7.2 * len(name)
    if note:
        parts.append(text(W - mr, ly, note, 11.5, INK2, 400, "end"))
    return svg(W, H, "".join(parts))


def coverage_chart(m) -> str:
    iv = m["intervals"]
    levels = ["80", "90", "95"]
    return bar_chart(
        "Prediction-interval coverage on 2,059 unseen test trades",
        "Share of later trades inside the interval; closer to the dashed target is better. Synthetic market, seed 42.",
        [f"{k}% interval" for k in levels],
        [("Gaussian (bell-curve) baseline", "#9aa7b6", [iv[k]["baseline_gaussian_homoskedastic"]["coverage"] * 100 for k in levels]),
         ("Static conformal", ORANGE, [iv[k]["static_mondrian_cqr"]["coverage"] * 100 for k in levels]),
         ("This engine (online-corrected)", BLUE, [iv[k]["adaptive_online"]["coverage"] * 100 for k in levels])],
        100, lambda v, lab=False: f"{v:.1f}%" if lab else f"{v:.0f}%", ref=[80, 90, 95],
        W=920)


def accuracy_chart(m) -> str:
    pts, fv = m["point_bps_vs_trade_spread"], m["point_price_pts_vs_latent_fair_value"]
    left = bar_chart(
        "Error vs next trade", "Mean absolute error, bp of spread (lower is better)", ["Mean absolute error"],
        [("This engine", BLUE, [pts["model_cqr_median"]["mae"]]),
         ("Peer-group only", "#9aa7b6", [pts["baseline_matrix_only"]["mae"]]),
         ("Last traded price", ORANGE, [pts["baseline_stale_last_trade"]["mae"]])],
        80, lambda v, lab=False: f"{v:.1f}" if lab else f"{v:.0f}", W=450, H=400)
    right = bar_chart(
        "Error vs true fair value", "Mean absolute error, price points per 100 face", ["Mean absolute error"],
        [("This engine", BLUE, [fv["model"]["mae"]]),
         ("Peer-group only", "#9aa7b6", [fv["baseline_matrix_only"]["mae"]]),
         ("Last traded price", ORANGE, [fv["baseline_stale_last_trade"]["mae"]])],
        2.0, lambda v, lab=False: f"{v:.2f}" if lab else f"{v:.1f}", W=450, H=400, legend=False)
    strip = lambda s: s.split(">", 1)[1].rsplit("</svg>", 1)[0]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="920" height="400" viewBox="0 0 920 400" {FONT}>'
            f'<rect width="920" height="400" fill="#fff"/><g>{strip(left)}</g><g transform="translate(470,0)">{strip(right)}</g></svg>')


# ----------------------------------------------------------------------------- dashboard
def dashboard(row) -> str:
    f = lambda k: float(row[k])
    W, H = 1000, 560
    p = [f'<rect x="0" y="0" width="{W}" height="64" fill="{NAVY}"/>',
         text(28, 30, f"Valuation card  |  {row['bond_id']}", 19, "#ffffff", 700),
         text(28, 51, f"{row['rating']}  ·  {row['sector']}  ·  {f('tenor_years'):.1f}y to maturity  ·  as of {row['asof']}", 13, "#b9c6d6"),
         text(W - 28, 30, "Grade " + row["reliability_grade"], 19, "#ffffff", 700, "end"),
         text(W - 28, 51, f"reliability {f('reliability_score'):.0f}/100", 13, "#b9c6d6", 400, "end")]
    dsl = row["days_since_last_trade"]
    traded = "never traded" if dsl in ("", "nan") else ("traded on valuation date" if float(dsl) == 0 else f"last traded {int(float(dsl))} days ago")
    tiles = [("Fair clean price", f"{f('fair_clean_price'):.2f}", "per 100 face"),
             ("Yield to maturity", f"{f('ytm') * 100:.2f}%", ""),
             ("Fair Z-spread", f"{f('fair_spread_bps'):.0f} bp", ""),
             ("Liquidity", row["liquidity_tier"].split("_")[0], traded)]
    for i, (a, b, c) in enumerate(tiles):
        x = 28 + i * 240
        p += [f'<rect x="{x}" y="86" width="222" height="92" rx="5" fill="#fff" stroke="{GRID}"/>',
              text(x + 16, 110, a, 12.5, INK2), text(x + 16, 146, b, 28, NAVY, 700), text(x + 16, 167, c, 12, INK2)]
    # interval ladder
    p.append(text(28, 212, "Prediction intervals (price)", 15, NAVY, 700))
    lo95, hi95 = f("price_lo_95"), f("price_hi_95")
    span = hi95 - lo95
    x0, x1 = 210, 960
    X = lambda v: x0 + (v - lo95) / span * (x1 - x0) * 0.9 + (x1 - x0) * 0.05
    for i, (lv, col) in enumerate((("95", "#c9dcf5"), ("90", "#8db7ec"), ("80", BLUE))):
        lo, hi = f(f"price_lo_{lv}"), f(f"price_hi_{lv}")
        y = 232 + i * 30
        p += [text(28, y + 15, f"{lv}% interval", 13, INK), f'<rect x="{X(lo):.1f}" y="{y}" width="{X(hi) - X(lo):.1f}" height="20" rx="4" fill="{col}"/>',
              text(X(lo) - 6, y + 15, f"{lo:.2f}", 12, INK2, 400, "end"), text(X(hi) + 6, y + 15, f"{hi:.2f}", 12, INK2)]
    fx = X(f("fair_clean_price"))
    p += [f'<line x1="{fx:.1f}" x2="{fx:.1f}" y1="226" y2="318" stroke="{NAVY}" stroke-width="2.5"/>',
          text(fx, 334, f"fair {f('fair_clean_price'):.2f}", 12, NAVY, 700, "middle")]
    # decomposition
    p.append(text(28, 372, "Why this spread (bp)", 15, NAVY, 700))
    parts = [("Peer credit level", f("peer_credit_spread_bps"), BLUE), ("Bond / issuer premium", f("bond_specific_premium_bps"), ORANGE),
             ("Model adjustment", f("model_adjustment_bps"), AQUA)]
    tot = sum(abs(v) for _, v, _ in parts) or 1
    x = 28
    for name, v, col in parts:
        w = max(abs(v) / tot * 560, 3)
        p.append(f'<rect x="{x:.1f}" y="386" width="{w - 2:.1f}" height="26" rx="3" fill="{col}"/>')
        x += w
    p.append(text(28 + 560 + 14, 404, f"= {f('fair_spread_bps'):.0f} bp fair spread", 14, NAVY, 700))
    for i, (name, v, col) in enumerate(parts):
        p += [f'<rect x="{28 + i * 200}" y="424" width="12" height="12" rx="2" fill="{col}"/>', text(46 + i * 200, 435, f"{name}  {v:+.0f}", 12.5, INK)]
    # stress
    p.append(text(28, 478, "Stress tests (full revaluation, % price change)", 15, NAVY, 700))
    st = [("+100 bp", f("stress_up100bp_pct")), ("-100 bp", f("stress_down100bp_pct")), ("+200 bp", f("stress_up200bp_pct")),
          ("1-notch downgrade", f("stress_downgrade1_pct")), ("2-notch downgrade", f("stress_downgrade2_pct")), ("Liquidity drought", f("stress_liquidity_pct"))]
    for i, (name, v) in enumerate(st):
        x = 28 + i * 158
        col = GREEN if v > 0.005 else RED if v < -0.005 else INK2
        p += [f'<rect x="{x}" y="490" width="148" height="54" rx="5" fill="#fff" stroke="{GRID}"/>',
              text(x + 12, 510, name, 12, INK2), text(x + 12, 534, f"{v:+.2f}%", 18, col, 700)]
    return svg(W, H, "".join(p))


def main(out_dir: str) -> None:
    out = Path(out_dir)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((out / "valuations_asof.csv").open(encoding="utf-8")))
    # the same representative bond the report uses: active tier, closest to the median maturity
    act = [r for r in rows if r["liquidity_tier"].startswith("T1")]
    import statistics
    med = statistics.median(float(r["tenor_years"]) for r in act)
    row = min(act, key=lambda r: abs(float(r["tenor_years"]) - med))
    assets = {"architecture_overview.svg": architecture(), "prediction_coverage.svg": coverage_chart(m),
              "pricing_accuracy.svg": accuracy_chart(m), "valuation_dashboard.svg": dashboard(row)}
    for name, content in assets.items():
        (HERE / name).write_text(content, encoding="utf-8")
        print("wrote", HERE / name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
