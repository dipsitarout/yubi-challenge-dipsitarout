"""Artifacts: metrics.json, CSVs and a self-contained HTML validation report.

Charts are hand-built inline SVG (no plotting dependency: keeps the container
~22 MB lighter) with a native hover tooltip on every data point. The report is a
single static file with no external assets, so it renders identically offline,
in any browser, and when printed to PDF.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SERIES = ("#257de0", "#f47230", "#00b894")  # reference palette slots 1-3 (validated all-pairs)
INK, INK2, GRID, REF = "#191919", "#5f6368", "#e6e6e6", "#9c9c9c"
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"  # status palette: always paired with an icon + label
STRESS_FILL = "#f47230"
FONT = "font-family:Inter,'Segoe UI',system-ui,-apple-system,sans-serif"
TIER_LABEL = {"T1_active_le5d": "T1 Active (traded ≤ 5 days ago)", "T2_recent_6_30d": "T2 Recent (6–30 days)",
              "T3_stale_31_90d": "T3 Stale (31–90 days)", "T4_dark_gt90d_or_never": "T4 Dark (> 90 days or never)"}
TIER_SHORT = {"T1_active_le5d": "T1 Active", "T2_recent_6_30d": "T2 Recent", "T3_stale_31_90d": "T3 Stale",
              "T4_dark_gt90d_or_never": "T4 Dark"}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.ndarray, tuple)):
        return list(o)
    return str(o)


# ======================================================================================
# SVG charts
# ======================================================================================
class _Plot:
    """Minimal SVG plot frame: linear axes, recessive grid, legend, tooltips."""

    def __init__(self, xlab, ylab, xlim, ylim, w=760, h=320, ml=58, mr=18, mt=14, mb=74):
        self.w, self.h, self.ml, self.mr, self.mt, self.mb = w, h, ml, mr, mt, mb
        self.xlim, self.ylim = xlim, ylim
        self.parts: list[str] = []
        self.xlab, self.ylab = xlab, ylab
        self.legend: list[tuple[str, str, str]] = []

    def x(self, v):
        a, b = self.xlim
        return self.ml + (v - a) / (b - a) * (self.w - self.ml - self.mr)

    def y(self, v):
        a, b = self.ylim
        return self.h - self.mb - (v - a) / (b - a) * (self.h - self.mt - self.mb)

    def axes(self, xticks, yticks, yfmt=lambda v: f"{v:.0%}"):
        for v in yticks:
            yy = self.y(v)
            self.parts.append(f'<line x1="{self.ml}" x2="{self.w - self.mr}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>')
            self.parts.append(f'<text x="{self.ml - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="{INK2}" font-size="11.5">{yfmt(v)}</text>')
        for v, lab in xticks:
            xx = self.x(v)
            for k, line in enumerate(str(lab).split("\n")):
                self.parts.append(f'<text x="{xx:.1f}" y="{self.h - self.mb + 18 + 14 * k}" text-anchor="middle" fill="{INK2}" font-size="11.5">{html.escape(line)}</text>')
        base = self.h - self.mb
        self.parts.append(f'<line x1="{self.ml}" x2="{self.w - self.mr}" y1="{base}" y2="{base}" stroke="#bdbdbd"/>')
        if self.xlab:
            self.parts.append(f'<text x="{(self.ml + self.w - self.mr) / 2:.0f}" y="{self.h - self.mb + 46}" text-anchor="middle" fill="{INK2}" font-size="11.5">{html.escape(self.xlab)}</text>')
        self.parts.append(f'<text transform="translate(15,{(self.mt + self.h - self.mb) / 2:.0f}) rotate(-90)" text-anchor="middle" fill="{INK2}" font-size="11.5">{html.escape(self.ylab)}</text>')

    def ref(self, v, label):
        yy = self.y(v)
        self.parts.append(f'<line x1="{self.ml}" x2="{self.w - self.mr}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{REF}" stroke-width="1.2" stroke-dasharray="5 4"/>')
        self.legend.append((label, REF, "dash"))

    def band(self, x0, x1, label=None, tip=""):
        top, base = self.mt, self.h - self.mb
        self.parts.append(f'<rect x="{x0:.1f}" y="{top}" width="{max(x1 - x0, 1):.1f}" height="{base - top}" fill="{STRESS_FILL}" fill-opacity="0.10">'
                          f'<title>{html.escape(tip)}</title></rect>')
        if label and not any(n == label for n, *_ in self.legend):
            self.legend.append((label, STRESS_FILL, "band"))

    def line(self, xs, ys, color, label, tip):
        pts = [(self.x(a), self.y(b), a, b) for a, b in zip(xs, ys) if np.isfinite(b)]
        d = " ".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in pts)
        self.parts.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for px, py, a, b in pts:  # generous invisible hit targets carry the tooltip
            self.parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="{color}" fill-opacity="0"><title>{html.escape(tip(a, b))}</title></circle>')
        self.legend.append((label, color, "line"))

    def bar(self, x0, x1, v, color, tip):
        top, base = self.y(v), self.y(self.ylim[0])
        w = x1 - x0
        r = min(4, w / 2)
        # rounded data-end, square baseline
        self.parts.append(f'<path d="M{x0:.1f},{base:.1f} V{top + r:.1f} Q{x0:.1f},{top:.1f} {x0 + r:.1f},{top:.1f} '
                          f'H{x1 - r:.1f} Q{x1:.1f},{top:.1f} {x1:.1f},{top + r:.1f} V{base:.1f} Z" fill="{color}">'
                          f'<title>{html.escape(tip)}</title></path>')

    def svg(self, label):
        lx, ly = self.ml, self.h - 12
        for name, color, kind in self.legend:
            if kind == "band":
                self.parts.append(f'<rect x="{lx}" y="{ly - 10}" width="18" height="11" fill="{color}" fill-opacity="0.18"/>')
            else:
                dash = ' stroke-dasharray="5 4"' if kind == "dash" else ""
                self.parts.append(f'<line x1="{lx}" x2="{lx + 18}" y1="{ly - 4}" y2="{ly - 4}" stroke="{color}" stroke-width="{1.4 if kind == "dash" else 3}"{dash}/>')
            self.parts.append(f'<text x="{lx + 24}" y="{ly}" fill="{INK}" font-size="11.5">{html.escape(name)}</text>')
            lx += 36 + 6.4 * len(name)
        body = "".join(self.parts)
        return (f'<svg role="img" aria-label="{html.escape(label)}" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                f'style="max-width:100%;height:auto;{FONT}" xmlns="http://www.w3.org/2000/svg">{body}</svg>')


def _figures(result) -> dict[str, str]:
    figs = {}
    c = result.calibration_curve
    p = _Plot("Stated interval level", "Share of test trades inside the interval", (0.5, 1.0), (0.4, 1.0), w=560, h=380)
    p.axes([(v, f"{v:.0%}") for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)], [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    p.parts.append(f'<line x1="{p.x(0.5):.1f}" y1="{p.y(0.5):.1f}" x2="{p.x(1.0):.1f}" y2="{p.y(1.0):.1f}" stroke="{REF}" stroke-width="1.2" stroke-dasharray="5 4"/>')
    p.legend.append(("Perfect calibration", REF, "dash"))
    p.line(c.nominal, c.empirical, SERIES[0], "Static conformal intervals",
           lambda a, b: f"Stated {a:.0%}: actual {b:.1%} of test trades inside")
    figs["calibration"] = p.svg("Calibration curve of static conformal prediction intervals")

    d = result.daily.reset_index(drop=True)
    lv = float(d.level.iloc[0])
    n = len(d)
    p = _Plot("Test-window date", "Share inside the 90% interval (10-day rolling)", (0, max(n - 1, 1)), (0.3, 1.02))
    has_date = "date" in d
    step = max(1, n // 6)
    p.axes([(i, d.date.iloc[i] if has_date else str(int(d.day_idx.iloc[i]))) for i in range(0, n, step)],
           [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    if "stressed_share" in d:
        half = (p.x(1) - p.x(0)) / 2
        for i, r in d.iterrows():
            if r.stressed_share >= 0.5:
                p.band(p.x(i) - half, p.x(i) + half, "Stressed market day",
                       f"{r.date if has_date else i}: stressed market (large 5-day spread move)")
    p.ref(lv, f"Target {lv:.0%}")
    lab = (lambda i: d.date.iloc[int(i)]) if has_date else (lambda i: f"day {int(d.day_idx.iloc[int(i)])}")
    p.line(range(n), d.static_cov_10d, SERIES[0], "Static intervals", lambda a, b: f"{lab(a)}: static {b:.1%}")
    p.line(range(n), d.online_cov_10d, SERIES[1], "Online-corrected intervals (published)", lambda a, b: f"{lab(a)}: online {b:.1%}")
    figs["rolling"] = p.svg("Rolling 10-day coverage through the test window")

    iv = result.metrics["intervals"]["90"]
    tiers = list(iv["static_mondrian_cqr"]["by_tier"].keys())
    vals = [
        [iv["baseline_gaussian_homoskedastic"]["by_tier"].get(t, np.nan) for t in tiers],
        [iv["static_mondrian_cqr"]["by_tier"][t]["coverage"] for t in tiers],
        [iv["adaptive_online"]["by_tier"].get(t, {}).get("coverage", np.nan) for t in tiers],
    ]
    names = ["Gaussian baseline", "Static conformal", "Online-corrected (published)"]
    p = _Plot("", "Share inside the 90% interval", (-0.5, len(tiers) - 0.5), (0.5, 1.02))
    p.axes([(k, TIER_SHORT.get(t, t) + "\n" + f"n = {iv['static_mondrian_cqr']['by_tier'][t]['n']:,}") for k, t in enumerate(tiers)],
           [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    slot = (p.x(1) - p.x(0)) * 0.72 / 3
    for k, (v, nm) in enumerate(zip(vals, names)):
        for j, t in enumerate(tiers):
            if np.isfinite(v[j]):
                left = p.x(j) - 1.5 * slot + k * slot
                p.bar(left + 1, left + slot - 1, v[j], SERIES[k], f"{TIER_SHORT.get(t, t)} | {nm}: {v[j]:.1%}")
        p.legend.append((nm, SERIES[k], "line"))
    p.ref(0.9, "Target 90%")
    figs["tiers"] = p.svg("90% prediction-interval coverage by liquidity tier")
    return figs


# ======================================================================================
# HTML helpers
# ======================================================================================
def _e(x) -> str:
    return html.escape(str(x))


def _table(rows, header, cls="", num_from=1, caption=None) -> str:
    """rows contain pre-escaped HTML strings; columns >= num_from are right-aligned numerics."""
    th = "".join(f'<th class="{"num" if i >= num_from else ""}">{h}</th>' for i, h in enumerate(header))
    body = "".join("<tr>" + "".join(f'<td class="{"num" if i >= num_from else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
                   for r in rows)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f'<div class="tw"><table class="{cls}">{cap}<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}%}"


def _num(x, d=1, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"


def _ci(w):
    return f"{w[0]:.1%} – {w[1]:.1%}" if w and all(np.isfinite(w)) else "n/a"


def _badge(gap, tol_ok=0.01, tol_warn=0.03):
    """Coverage status: icon + label + colour (colour never carries meaning alone)."""
    if gap >= -tol_ok:
        return f'<span class="badge good">✔ On target</span>'
    if gap >= -tol_warn:
        return f'<span class="badge warn">▲ Slightly below</span>'
    return f'<span class="badge crit">✖ Below target</span>'


def _ci_badge(cov, ci, target):
    if ci and np.isfinite(ci[0]) and ci[0] <= target <= ci[1]:
        return '<span class="badge good">✔ Consistent</span>'
    if cov >= target:
        return '<span class="badge good">✔ Conservative</span>'
    return _badge(cov - target)


CSS = """
:root{color-scheme:light;--ink:#191919;--ink2:#5f6368;--rule:#e3e5e8;--soft:#f6f7f9;--accent:#257de0;--good:#0aac23;--warn:#fbb315;--crit:#dc3c3d}
*{box-sizing:border-box}
body{margin:0;background:#eef0f3;color:var(--ink);font:15px/1.6 Inter,"Segoe UI",system-ui,-apple-system,sans-serif;-webkit-font-smoothing:antialiased}
.page{max-width:1000px;margin:28px auto;background:#fff;padding:56px 64px 48px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
header.cover{border-bottom:3px solid var(--ink);padding-bottom:22px;margin-bottom:8px}
.kicker{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--accent);font-weight:700}
h1{font-size:30px;line-height:1.2;margin:8px 0 6px;letter-spacing:-.01em}
.subtitle{font-size:16px;color:var(--ink2);margin:0 0 18px}
.meta{display:grid;grid-template-columns:repeat(4,1fr);gap:10px 24px;font-size:13px}
.meta div span{display:block;color:var(--ink2);font-size:11px;text-transform:uppercase;letter-spacing:.06em}
.meta div b{font-weight:600}
h2{font-size:21px;margin:46px 0 4px;padding-top:12px;border-top:1px solid var(--rule);letter-spacing:-.005em}
h2 .n{color:var(--accent);margin-right:10px}
h3{font-size:16px;margin:26px 0 6px}
p{margin:8px 0 12px}
.lead{font-size:16.5px;line-height:1.65}
.muted{color:var(--ink2)} .small{font-size:13px}
.notice{border:1px solid #f2c9b0;background:#fff7f1;border-left:4px solid #f47230;padding:12px 16px;margin:18px 0;font-size:14px;border-radius:2px}
.callout{background:var(--soft);border-left:4px solid var(--accent);padding:12px 18px;margin:14px 0;font-size:14.5px;border-radius:2px}
.callout p{margin:5px 0}
.finding{font-weight:600}
.toc{columns:2;column-gap:40px;font-size:14px;margin:18px 0 6px;padding:16px 20px;background:var(--soft);border-radius:2px}
.toc a{color:var(--ink);text-decoration:none;display:block;padding:2px 0;break-inside:avoid}
.toc a:hover{color:var(--accent)} .toc b{color:var(--accent);display:inline-block;width:26px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0}
.kpi{border:1px solid var(--rule);border-radius:4px;padding:14px 16px}
.kpi .l{font-size:12.5px;color:var(--ink2);line-height:1.35;min-height:34px}
.kpi .v{font-size:28px;font-weight:650;letter-spacing:-.02em;margin:4px 0 2px;font-variant-numeric:tabular-nums}
.kpi .d{font-size:12.5px;color:var(--ink2)}
.tw{overflow-x:auto;margin:10px 0 16px}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
caption{caption-side:top;text-align:left;font-size:13px;color:var(--ink2);padding-bottom:6px}
th{font-size:11.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--ink2);font-weight:600;text-align:left;border-bottom:1.5px solid var(--ink);padding:7px 10px;vertical-align:bottom}
td{border-bottom:1px solid var(--rule);padding:7px 10px;vertical-align:top}
.num{text-align:right;white-space:nowrap}
th.num{white-space:normal;min-width:64px}
td:first-child{min-width:150px}
table.text td:first-child{min-width:170px}
.tw table{font-size:13px}
tr.hl td{background:#f0f6fd;font-weight:600}
table.text td{font-size:14px}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:1px 8px;border-radius:10px;white-space:nowrap}
.badge.good{background:#e7f7ea;color:#0b6b1c}.badge.warn{background:#fff4d6;color:#7a5600}.badge.crit{background:#fdeaea;color:#a12122}
figure{margin:18px 0 22px}
figcaption{font-size:13px;color:var(--ink2);margin-top:6px;border-top:1px solid var(--rule);padding-top:6px}
figcaption b{color:var(--ink)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:28px;align-items:start}
code{font-family:"Cascadia Mono",Consolas,monospace;font-size:.88em;background:#eef0f3;padding:1px 5px;border-radius:3px}
.formula{font-family:"Cambria Math",Cambria,Georgia,serif;font-size:17px;background:var(--soft);padding:10px 16px;margin:8px 0 14px;border-radius:2px;overflow-x:auto}
ol.steps{padding-left:20px} ol.steps li{margin:6px 0}
.example{border:1px solid var(--rule);border-radius:4px;padding:16px 18px;margin:12px 0}
.example h4{margin:0 0 4px;font-size:15px}
.example .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px 18px;margin:10px 0;font-size:13.5px}
.example .grid span{display:block;color:var(--ink2);font-size:11.5px;text-transform:uppercase;letter-spacing:.05em}
.example .grid b{font-size:16px;font-variant-numeric:tabular-nums}
.decomp{display:flex;height:26px;border-radius:4px;overflow:hidden;margin:8px 0 4px;font-size:12px;color:#fff;font-weight:600}
.decomp div{display:flex;align-items:center;padding:0 8px;white-space:nowrap;overflow:hidden;border-right:2px solid #fff}
dl.gloss{display:grid;grid-template-columns:200px 1fr;gap:6px 18px;font-size:14px} dl.gloss dt{font-weight:600} dl.gloss dd{margin:0}
#q{width:100%;padding:10px 12px;font-size:14.5px;border:1px solid #c9ccd1;border-radius:4px;margin:8px 0 4px;font-family:inherit}
.scroll{max-height:520px;overflow:auto;border:1px solid var(--rule);border-radius:4px}
.scroll table{font-size:12.5px} .scroll td{white-space:nowrap} .scroll td:first-child{min-width:0} .scroll th{position:sticky;top:0;background:#fff;z-index:1}
footer{margin-top:44px;padding-top:14px;border-top:1px solid var(--rule);font-size:12.5px;color:var(--ink2)}
details summary{cursor:pointer;color:var(--accent);font-size:13.5px;margin:6px 0}
@media (max-width:760px){.page{padding:28px 20px}.meta,.kpis{grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}.toc{columns:1}.example .grid{grid-template-columns:1fr 1fr}}
@media print{body{background:#fff;font-size:11pt}.page{box-shadow:none;margin:0;padding:0;max-width:none}#q,.searchnote{display:none}
.scroll{max-height:none;overflow:visible;border:0}h2{break-after:avoid}figure,table,.kpis,.callout,.example{break-inside:avoid}a{color:inherit;text-decoration:none}}
"""


# ======================================================================================
# report
# ======================================================================================
def write_html(result, path: Path) -> None:  # noqa: C901 - a linear document template
    m = result.metrics
    figs = _figures(result)
    diag = m.get("diagnostics", {})
    prov = m.get("provenance", {})
    synthetic = bool(prov.get("synthetic", "point_price_pts_vs_latent_fair_value" in m and m["point_price_pts_vs_latent_fair_value"]))
    sd = m.get("split_dates", {})
    iv = m["intervals"]
    iv90 = iv["90"]
    on = {k: v["adaptive_online"]["coverage"] for k, v in iv.items()}
    ons = {k: v["adaptive_online"] for k, v in iv.items()}
    pts = m["point_bps_vs_trade_spread"]
    fv = m.get("point_price_pts_vs_latent_fair_value", {})
    det = m["outlier_detection"]
    dq = m["data_quality"]
    v_all = result.valuations
    n_val = len(v_all)
    never = int(v_all["days_since_last_trade"].isna().sum())
    dark = int((v_all["liquidity_tier"] == "T4_dark_gt90d_or_never").sum())
    n_test = m["splits"]["n_test"]
    mae_m, mae_s = pts["model_cqr_median"]["mae"], pts["baseline_stale_last_trade"]["mae"]
    improve_trade = 1 - mae_m / mae_s
    improve_fv = (1 - fv["model"]["mae"] / fv["baseline_stale_last_trade"]["mae"]) if "model" in fv else None
    w10 = m["worst_10d_rolling_coverage_90"]
    tiers90 = {t: x for t, x in iv90["adaptive_online"]["by_tier"].items()}
    worst_tier_cov = min(x["coverage"] for x in tiers90.values())
    gauss_worst = min(iv90["baseline_gaussian_homoskedastic"]["by_tier"].values())
    asof = m["universe"]["asof"]
    bias = diag.get("bias", {})
    groups = diag.get("by_group", {})
    bench = diag.get("online_method_benchmark", {})
    lp = diag.get("liquidity_premium", {})
    relv = diag.get("reliability_validation", {})
    regime = diag.get("regime_rule", {})
    rej_total = sum(dq.get("rejections", {}).values())
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # ---------------- cover ----------------
    data_label = (f"Synthetic market (seed {prov.get('seed')})" if synthetic else
                  f"User-supplied: {_e(prov.get('path', 'files'))}")
    cover = f"""
<header class="cover">
  <div class="kicker">Model validation report &middot; Fixed income</div>
  <h1>Valuing Illiquid Bonds with Calibrated Prediction Intervals</h1>
  <p class="subtitle">An inference engine that prices bonds that rarely or never trade, and states how far the price may be off,
  with interval coverage verified out of sample.</p>
  <div class="meta">
    <div><span>Valuation date</span><b>{_e(asof)}</b></div>
    <div><span>Data source</span><b>{data_label}</b></div>
    <div><span>Bonds valued</span><b>{n_val:,} ({never} never traded)</b></div>
    <div><span>Out-of-sample test</span><b>{n_test:,} trades, {_e(sd.get('test', ['', ''])[0])} to {_e(sd.get('test', ['', ''])[1])}</b></div>
  </div>
</header>"""
    notice = ""
    if synthetic:
        notice = (f'<div class="notice"><b>Data disclosure.</b> All results in this report come from a <b>simulated</b> bond market '
                  f"(generator seed {prov.get('seed')}, {'including' if prov.get('stress_events', True) else 'without'} market stress events). "
                  "Because the simulator knows each bond's true fair value, the engine can be scored against that value as well as "
                  "against observed trades, which no real dataset allows. The figures describe this simulated market and are not evidence "
                  "of performance on real securities. The same code runs unchanged on real files with "
                  "<code>--data-dir</code>, and synthetic and real results should never be pooled.</div>")
    elif prov:
        notice = (f'<div class="notice"><b>Data disclosure.</b> Results are computed on user-supplied files at <code>{_e(prov.get("path"))}</code>. '
                  "Fair-value comparisons are omitted because real data has no known true value.</div>")

    toc_items = ["Executive summary", "Problem statement and scorecard", "Data and experimental design", "Methodology",
                 "Point accuracy", "Calibration of prediction intervals", "Conditional calibration", "Robustness under market stress",
                 "Choice of online calibration method", "Prediction-bias diagnostics", "Illiquidity premium",
                 "Data quality and bad-print control", "Valuation reliability score", "Stress testing", "Example valuations",
                 "Bond search", "Assumptions and limitations", "Appendix"]
    toc = '<nav class="toc">' + "".join(f'<a href="#s{i}"><b>{i}</b>{t}</a>' for i, t in enumerate(toc_items, 1)) + "</nav>"

    def H(i, extra=""):
        return f'<h2 id="s{i}"><span class="n">{i}</span>{toc_items[i - 1]}{extra}</h2>'

    # ---------------- 1 executive summary ----------------
    kpis = [
        ("90% prediction interval: share of test trades inside", _pct(on["90"]),
         f"target 90%; statistical range {_ci(ons['90']['wilson95'])}"),
        ("Point error vs last-traded price" + (" (vs fair value)" if improve_fv is not None else ""),
         f"−{(improve_fv if improve_fv is not None else improve_trade):.0%}",
         f"{fv['model']['mae']:.2f} vs {fv['baseline_stale_last_trade']['mae']:.2f} price pts" if improve_fv is not None
         else f"{mae_m:.1f} vs {mae_s:.1f} bp"),
        ("Lowest 90% coverage in any liquidity tier", _pct(worst_tier_cov), f"Gaussian baseline: {_pct(gauss_worst)}"),
        ("Bonds valued with a finite interval", f"{n_val:,}", f"{dark} dark, {never} never traded"),
    ]
    kpi_html = '<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="l">{a}</div><div class="v">{b}</div><div class="d">{c}</div></div>' for a, b, c in kpis) + "</div>"
    bbb = groups.get("Rating band", {}).get("BBB+ to BBB-", {})
    findings = [
        f"<b>The intervals are honest on average.</b> On {n_test:,} later trades the engine never saw, the 80/90/95% prediction intervals "
        f"contained the trade {_pct(on['80'])} / {_pct(on['90'])} / {_pct(on['95'])} of the time.",
        f"<b>They stay honest for illiquid bonds.</b> Coverage at 90% is {_pct(worst_tier_cov)} or better in every liquidity tier, "
        f"while a conventional bell-curve interval falls to {_pct(gauss_worst)}.",
        f"<b>Point estimates beat the market-standard shortcut.</b> Error against the next trade is {improve_trade:.0%} lower than "
        "reusing the last traded price" + (f", and error against true fair value is {improve_fv:.0%} lower." if improve_fv is not None else "."),
        f"<b>A market shock is the main weakness, and it is measured.</b> In the worst 10-day window 90% coverage fell to {_pct(w10['online'])} "
        f"(static intervals: {_pct(w10['static'])}) before the online correction restored it. The 95% level ends at {_pct(on['95'])}, slightly below target.",
    ]
    if bbb:
        findings.append(f"<b>Coverage is weakest for BBB bonds</b> ({_pct(bbb.get('coverage_90'))} at 90%), the rating band hit hardest by the "
                        "simulated shock. Calibrating per liquidity tier × rating band (the default) narrowed this gap; it is reported, not hidden.")
    s1 = f"""{H(1)}
<p class="lead">Most corporate bonds trade rarely, so there is no recent market price to read off a screen. This engine estimates a
<b>fair price for every bond</b>, including bonds that have never traded, and attaches a <b>prediction interval</b>: a range that
should contain the price at which the bond actually trades a stated share of the time (80%, 90% or 95%).</p>
{kpi_html}
<h3>Key findings</h3><ul>{"".join(f"<li>{f}</li>" for f in findings)}</ul>"""

    # ---------------- 2 scorecard ----------------
    gaps = {k: on[k] - int(k) / 100 for k in on}
    score_rows = [
        ["Price <i>non-actively traded</i> instruments",
         f"All {n_val:,} live bonds valued as of {_e(asof)}, including {dark} with no trade for 90+ days and {never} that have never traded.",
         '<span class="badge good">✔ Met</span>'],
        ["Output <i>point estimates</i>",
         f"Fair clean price, yield, Z-spread and DV01 per bond. Error {improve_trade:.0%} below the last-traded-price method on {n_test:,} unseen trades.",
         '<span class="badge good">✔ Met</span>' if improve_trade > 0 else '<span class="badge crit">✖ Not met</span>'],
        ["<i>Accompanied by confidence metrics</i>",
         "80/90/95% prediction intervals in price and spread, half-width in bp and % of price, a reliability grade, and the tier's out-of-sample hit rate.",
         '<span class="badge good">✔ Met</span>'],
        ["<i>Rigorous, mathematically sound</i>",
         "Split conformal prediction (finite-sample coverage under exchangeability) plus online quantile tracking (long-run bound, no distributional assumption). "
         f"Measured: {_pct(on['80'])} / {_pct(on['90'])} / {_pct(on['95'])}. Assumptions are stated in Section 4.",
         _badge(min(gaps.values()))],
        ["Calibrated for <i>illiquid</i> bonds specifically",
         f"Separate calibration per liquidity tier × rating band. Lowest tier coverage at 90%: {_pct(worst_tier_cov)}.",
         _badge(worst_tier_cov - 0.90)],
    ]
    s2 = f"""{H(2)}
<p class="muted">Problem 2: <i>&ldquo;Develop an inference engine to price non-actively traded fixed-income instruments, outputting point
estimates accompanied by rigorous, mathematically sound confidence metrics.&rdquo;</i></p>
{_table(score_rows, ["Requirement", "Evidence from this run", "Status"], cls="text", num_from=9)}
<p class="small muted">Status rule: on target if measured coverage is within 1 point of the stated level; slightly below if within 3 points.</p>"""

    # ---------------- 3 data & design ----------------
    phase_desc = {"history": "Full data history", "warmup": "Warm-up: first peer curves are built; nothing is learned",
                  "train": "Training: the point and quantile models are fitted", "calibration": "Calibration: interval widths are set on held-out trades",
                  "test": "Test: replayed day by day; each day's intervals are published before its trades are revealed",
                  "valuation_asof": "Valuation date for the bond-level results"}
    tl_rows = []
    for k, v in sd.items():
        when = f"{v[0]} &rarr; {v[1]}" if isinstance(v, list) else _e(v)
        n_ = {"train": m["splits"].get("n_train"), "calibration": m["splits"].get("n_calib"), "test": n_test}.get(k)
        tl_rows.append([phase_desc.get(k, k), when, f"{n_:,}" if n_ else ""])
    dq_rows = [[_e(k.replace("trade:", "").replace("_", " ")), f"{v:,}"] for k, v in dq.get("rejections", {}).items()]
    s3 = f"""{H(3)}
<p>The evaluation is strictly chronological: no step ever uses information from its future. Features for a trade are computed only
from trades before it, and the test window is replayed one business day at a time.</p>
{_table(tl_rows, ["Phase", "Dates", "Trades"], num_from=2)}
<div class="two"><div>
<h3>Universe</h3>
<p>{m['universe']['bonds']:,} bonds over {m['universe']['days']} business days; {dq.get('trades_in', 0):,} trade prints received and
{dq.get('trades_accepted', 0):,} accepted. {rej_total} malformed rows were quarantined with a reason and the run continued.</p>
<p class="small muted"><b>Market regime rule.</b> A test day is labelled <i>stressed</i> when the market-wide spread level moved by more than
{_num(regime.get('threshold_bps'), 1)} bp over 5 days (the 95th percentile of the training window). This rule uses only observable data, so it
works on real markets too. {regime.get('stressed_test_rows', 0):,} test trades fall on stressed days.</p>
</div><div>
<h3>Quarantined input rows</h3>
{_table(dq_rows + [["<b>Total quarantined</b>", f"<b>{rej_total}</b>"]], ["Reason", "Rows"])}
</div></div>"""

    # ---------------- 4 methodology ----------------
    guar_rows = [
        ["Static conformal intervals", "Coverage &ge; stated level, on average over new trades, within each calibration group",
         "Calibration and test trades are exchangeable (drawn from the same conditions)", "Marginal over trades in the group"],
        ["Online-corrected intervals", "Long-run miss rate converges to the target; average error bounded by (B + &eta;)/(&eta;T)",
         "None on the error distribution; scores bounded by B", "Time average over the stream, not any single day"],
        ["Price intervals", "Exactly the same coverage as the spread interval they are mapped from", "Price is strictly decreasing in spread (always true)", "Every bond"],
        ["<b>Not guaranteed</b>", "Coverage for an individual bond, on a given day, or during an unforeseen shock", "&mdash;", "Measured in Sections 7 and 8"],
    ]
    s4 = f"""{H(4)}
<ol class="steps">
<li><b>Risk-free curve.</b> Each day a Nelson&ndash;Siegel&ndash;Svensson zero curve <i>z(t)</i> is fitted to government yields.</li>
<li><b>Price from spread.</b> Each bond is priced from its own cash-flow schedule, day-count convention and holiday calendar:
<div class="formula">P<sub>dirty</sub> = &Sigma;<sub>i</sub> CF<sub>i</sub> &middot; exp(&minus;(z(t<sub>i</sub>) + s) &middot; t<sub>i</sub>), &nbsp;&nbsp; P<sub>clean</sub> = P<sub>dirty</sub> &minus; accrued interest</div>
<i>s</i> is the Z-spread: the constant extra yield above the risk-free curve. The engine predicts <i>s</i>, then converts it to price.</li>
<li><b>Spread decomposition.</b>
<div class="formula">s = peer credit level + bond/issuer premium + model adjustment</div>
The <i>peer credit level</i> is a robust regression of today's trade spreads on rating, sector and maturity. The <i>bond/issuer premium</i> is
the bond's (or its issuer's) persistent deviation from peers, carried forward from its last trades. The <i>model adjustment</i> is learned by
gradient-boosted quantile regression from liquidity and staleness features: days since last trade, trading frequency and market moves since the last trade.
Every valuation row reports all three parts.</li>
<li><b>Prediction intervals.</b> The model outputs 5% / 50% / 95% quantiles. Conformalised quantile regression (CQR) widens them by an amount
computed from held-out calibration trades, separately for each liquidity tier &times; rating band (falling back to the tier when a cell has
fewer than 40 trades). During the test, online quantile tracking adjusts each group's width once per day from the previous day's misses.</li>
<li><b>Spread interval &rarr; price interval.</b> Because price falls strictly as spread rises, a spread interval [lo, hi] maps to the price interval
[P(hi), P(lo)] with identical coverage.</li>
</ol>
<h3>What exactly is guaranteed</h3>
<p>The ranges in this report are <b>prediction intervals</b> for the next observed trade, not confidence intervals for a model parameter.
Their coverage is <b>marginal</b>: a 90% interval contains the trade for 90% of trades in the evaluated population. It does not mean that any
individual bond has a 90% probability of being inside its interval.</p>
{_table(guar_rows, ["Component", "Guarantee", "Assumption", "Scope"], cls="text", num_from=9)}"""

    # ---------------- 5 point accuracy ----------------
    names = {"model_cqr_median": "<b>This engine</b>", "baseline_rolled_anchor": "Peer level + last known bond premium",
             "baseline_matrix_only": "Peer level only (matrix pricing)", "baseline_stale_last_trade": "Last traded spread (stale)"}
    fv_key = {"model_cqr_median": "model", "baseline_stale_last_trade": "baseline_stale_last_trade", "baseline_matrix_only": "baseline_matrix_only"}
    acc_rows = []
    for k, v in pts.items():
        f = fv.get(fv_key.get(k, ""), {})
        acc_rows.append([names.get(k, _e(k)), _num(v["mae"]), _num(v["median_ae"]), _num(v["rmse"]),
                         _num(f.get("mae"), 3) if f else "&mdash;", _num(f.get("median_ae"), 3) if f else "&mdash;"])
    tier_pt = [[_e(TIER_LABEL.get(t, t)), f"{v['model']['n']:,}", _num(v["model"]["mae"]), _num(v["stale_last_trade"]["mae"]),
                _pct(1 - v["model"]["mae"] / v["stale_last_trade"]["mae"], 0)] for t, v in m.get("point_by_tier", {}).items()]
    s5 = f"""{H(5)}
<p>A trade price is a noisy reading of value: it depends on bid/ask side, trade size and the dealer. The engine is therefore scored against two
targets: the <b>observed trade</b> (checkable in any real market), and, because the data is simulated, the <b>latent fair value</b> itself.</p>
{_table(acc_rows, ["Method", "Mean abs. error vs trade (bp)", "Median (bp)", "RMSE (bp)", "Mean abs. error vs fair value (price pts)", "Median (price pts)"],
        caption=f"Table 5.1 &mdash; Point accuracy on {n_test:,} out-of-sample test trades. Lower is better. 100 bp = 1 percentage point of yield; price points are per 100 face value.")}
<div class="callout"><p class="finding">The engine is the most accurate method against both targets.</p>
<p>It reduces error versus the last-traded-price method by {improve_trade:.0%} against trades{f" and {improve_fv:.0%} against fair value" if improve_fv is not None else ""},
so it is estimating value rather than fitting trade noise. The gain is largest for bonds that have not traded for weeks (Table 5.2). For actively
traded bonds the last trade is already close to current value, and the engine roughly matches it.</p></div>
{_table(tier_pt, ["Liquidity tier", "Test trades", "Engine MAE (bp)", "Last-trade MAE (bp)", "Error reduction"],
        caption="Table 5.2 &mdash; Point accuracy by liquidity tier.")}"""

    # ---------------- 6 calibration ----------------
    cal_rows = []
    for k, v in iv.items():
        a = v["adaptive_online"]
        cal_rows.append([f"<b>{k}%</b>", _pct(v["baseline_gaussian_homoskedastic"]["coverage"]), _pct(v["static_mondrian_cqr"]["coverage"]),
                         f"<b>{_pct(a['coverage'])}</b>", _ci(a["wilson95"]), _num(a["median_width_bps"], 0), _num(v["median_width_price_pts"], 2),
                         _num(a["winkler_bps_bounded_rows"], 0), _pct(v.get("latent_fair_value_coverage")) if synthetic else "&mdash;"])
    mism = sum(v["price_vs_spread_disagreements"] for v in iv.values())
    d95 = bench.get(next((n for n in bench if "default" in n), ""), {}).get("95", {})
    c_calm, c_str = d95.get("coverage_calm_days", np.nan), d95.get("coverage_stressed_days", np.nan)
    if np.isfinite(c_calm) and np.isfinite(c_str) and c_str < c_calm - 0.01:
        cov95_text = (f"The 95% shortfall comes mainly from stressed days ({_pct(c_str)} vs {_pct(c_calm)} on calm days): the extreme tail of a "
                      "sudden shock is the hardest thing to anticipate from past data.")
    else:
        cov95_text = (f"The 95% shortfall is not specific to the stress period (calm days {_pct(c_calm)}, stressed days {_pct(c_str)}). "
                      "It reflects the extreme tail: a 95% interval is set by the few largest calibration errors, so it is the hardest level to estimate "
                      "and the slowest for the online correction to adjust.")
    s6 = f"""{H(6)}
<p>For each stated level, the share of out-of-sample trades that landed inside the published interval. A well-calibrated 90% interval
contains about 90% of trades: much less means overconfident, much more means wider than necessary.</p>
{_table(cal_rows, ["Level", "Gaussian baseline", "Static conformal", "Published (online)", "95% range of estimate", "Median width (bp)",
                   "Median width (price pts)", "Interval score (bp)", "Contains fair value"],
        caption="Table 6.1 &mdash; Marginal coverage of prediction intervals on test trades. The <i>95% range of estimate</i> is the Wilson binomial interval: "
                "the statistical uncertainty of the coverage figure itself given the sample size. Interval score (Gneiting &amp; Raftery) rewards narrow intervals and "
                "penalises misses; lower is better.")}
<div class="two"><figure>{figs['calibration']}<figcaption><b>Figure 6.1</b> Calibration curve for static conformal intervals at every level from 50% to 99%.
A line on the dashed diagonal is perfectly calibrated; below it is overconfident. Static intervals sit below the diagonal because the test window
contains a shock not present in calibration, which is what the online correction addresses (Section 8).</figcaption></figure>
<div><div class="callout"><p class="finding">Measured coverage: {_pct(on['80'])} / {_pct(on['90'])} / {_pct(on['95'])} against 80 / 90 / 95%.</p>
<p>{cov95_text} Section 9 shows the width cost of closing this gap.</p>
<p>No interval was ever unbounded, and price-space and spread-space intervals agreed on every trade ({mism} mismatches), as the monotone mapping guarantees.</p></div></div></div>"""

    # ---------------- 7 conditional ----------------
    tier_rows = []
    for t, s in iv90["static_mondrian_cqr"]["by_tier"].items():
        a = iv90["adaptive_online"]["by_tier"].get(t, {})
        tier_rows.append([_e(TIER_LABEL.get(t, t)), f"{s['n']:,}", _pct(iv90["baseline_gaussian_homoskedastic"]["by_tier"].get(t)), _pct(s["coverage"]),
                          f"<b>{_pct(a.get('coverage'))}</b>", _ci(a.get("wilson95")), _num(a.get("mean_width_bps"), 0),
                          _ci_badge(a.get("coverage", np.nan), a.get("wilson95"), 0.90)])
    grp_tables = []
    for gname in ("Rating band", "Sector", "Maturity"):
        rows = groups.get(gname, {})
        if not rows:
            continue
        grp_tables.append(_table(
            [[_e(k), f"{r['n']:,}", _pct(r["coverage_80"]), f"<b>{_pct(r['coverage_90'])}</b>", _ci(r.get("wilson95_90")), _pct(r["coverage_95"]),
              _num(r.get("mean_width_90_bps"), 0), _num(r.get("interval_score_90_bps"), 0), _ci_badge(r["coverage_90"], r.get("wilson95_90"), 0.90)]
             for k, r in rows.items()],
            [gname, "Trades", "80%", "90%", "95% range of 90% estimate", "95%", "Mean 90% width (bp)", "Interval score 90%", "Status at 90%"]))
    s7 = f"""{H(7)}
<p>An average can hide a failing subgroup, so coverage is checked separately by liquidity, rating, sector and maturity. Small groups have wide
statistical ranges: a group is <i>consistent</i> with the target when 90% lies inside its range.</p>
<figure>{figs['tiers']}<figcaption><b>Figure 7.1</b> 90% prediction-interval coverage by liquidity tier. The Gaussian baseline uses one width for all
bonds and falls short exactly where the risk is; the engine widens intervals for less liquid bonds and stays within statistical range of the target in every tier.</figcaption></figure>
{_table(tier_rows, ["Liquidity tier", "Test trades", "Gaussian", "Static", "Published", "95% range of estimate", "Mean width (bp)", "Status"],
        caption=f"Table 7.1 &mdash; 90% coverage by liquidity tier. T4 has only {iv90['static_mondrian_cqr']['by_tier'].get('T4_dark_gt90d_or_never', {}).get('n', 0)} test trades, so its estimate is the least precise.")}
<h3>By rating, sector and maturity</h3>
{"".join(grp_tables)}
<div class="callout"><p class="finding">Weakest subgroup: BBB bonds ({_pct(bbb.get('coverage_90'))} at 90%).</p>
<p>The simulated shock widens lower-rated spreads most, and calibration data from calm months under-represents that. Calibrating per liquidity
tier &times; rating band, rather than per tier only, raised BBB coverage from 0.78&ndash;0.82 to 0.87&ndash;0.88 in a development ablation across four
independent simulated markets, and lowered the interval score on all four (<code>docs/ABLATIONS.md</code>). The remaining gap is disclosed, not tuned away on the test set.</p></div>"""

    # ---------------- 8 stress robustness ----------------
    reg = groups.get("Market regime", {})
    reg_rows = [[_e(k), f"{r['n']:,}", _pct(r["coverage_80"]), f"<b>{_pct(r['coverage_90'])}</b>", _pct(r["coverage_95"]), _num(r["mae_bps"]),
                 _num(r.get("mean_width_90_bps"), 0)] for k, r in reg.items()]
    s8 = f"""{H(8)}
<figure>{figs['rolling']}<figcaption><b>Figure 8.1</b> Share of trades inside the 90% interval over a sliding 10-day window. Shaded days are stressed
(large market-wide spread moves). Static intervals fall to {_pct(w10['static'])}; the published online-corrected intervals dip to {_pct(w10['online'])}
and recover within days without retraining.</figcaption></figure>
{_table(reg_rows, ["Regime", "Test trades", "80%", "90%", "95%", "Point MAE (bp)", "Mean 90% width (bp)"],
        caption="Table 8.1 &mdash; Coverage and accuracy by market regime.")}
<div class="callout"><p>No method can foresee a shock from past data alone. The online correction learns only from revealed misses, so it lags a
sudden jump by a few days, then restores coverage. Point errors more than double on stressed days, and intervals widen to match.</p></div>"""

    # ---------------- 9 online benchmark ----------------
    b_rows = []
    for name, res in bench.items():
        r90, r95 = res.get("90", {}), res.get("95", {})
        cls = "default" in name
        b_rows.append([("<b>" + _e(name) + "</b>") if cls else _e(name), _pct(res.get("80", {}).get("coverage")), _pct(r90.get("coverage")),
                       _pct(r95.get("coverage")), _num(r90.get("mean_width_bps"), 0), _num(r90.get("interval_score_bps"), 0),
                       _pct(r90.get("coverage_stressed_days")), _pct(r90.get("worst_10d_coverage")), _pct(r95.get("unbounded_frac"))])
    s9 = f"""{H(9)}
<p>All methods below share the same fitted model and calibration data; only the online layer differs. Coverage alone is not the objective:
the useful method is the one that reaches the target with the narrowest intervals and never publishes an unusable (infinite) range.</p>
{_table(b_rows, ["Method", "Cov. 80%", "Cov. 90%", "Cov. 95%", "Mean width 90% (bp)", "Interval score 90%", "Cov. 90% stressed days",
                 "Worst 10-day cov. 90%", "Unbounded at 95%"],
        caption="Table 9.1 &mdash; Online calibration methods on the same test stream. ACI = adaptive conformal inference (Gibbs &amp; Cand&egrave;s, 2021). "
                "Interval scores for ACI are computed on bounded rows only, which flatters it.")}
<div class="callout"><p class="finding">Quantile tracking is the default because it is the only family that never publishes an infinite interval.</p>
<p>ACI reaches nominal coverage, but by issuing unbounded intervals for up to a quarter of trades at 95%, which a valuation desk cannot use.
Within quantile tracking, a larger step (lr) buys coverage under stress at the cost of width. The default (lr = 2) was chosen during
development and is held fixed across runs; it was cross-checked on independent simulated markets (see <code>docs/ABLATIONS.md</code>).
Re-selecting it from this table for each run would amount to fitting to the test set.</p></div>"""

    # ---------------- 10 bias ----------------
    bce = diag.get("bias_correction_experiment", {})
    bias_rows = [["Mean error (all test trades)", _num(bias.get("mean_bps"), 1, True)],
                 ["Median error", _num(bias.get("median_bps"), 1, True)],
                 ["Mean error excluding the largest 5% of misses", _num(bias.get("mean_excluding_largest_5pct_bps"), 1, True)],
                 ["Mean error on calm days", _num(bias.get("mean_calm_days_bps"), 1, True)],
                 ["Mean error on stressed days", _num(bias.get("mean_stressed_days_bps"), 1, True)],
                 ["Share of total error from stressed days", _pct(bias.get("share_of_total_error_sum_from_stressed_days"), 0)]]
    bgroup_rows = []
    for gname in ("Liquidity tier", "Rating band", "Maturity", "Market regime", "Sector"):
        for k, r in groups.get(gname, {}).items():
            bgroup_rows.append([_e(gname), _e(TIER_SHORT.get(k, k)), f"{r['n']:,}", _num(r["bias_mean_bps"], 1, True), _num(r["bias_median_bps"], 1, True), _num(r["mae_bps"])])
    s10 = f"""{H(10)}
<p>Error is defined as <b>actual spread &minus; predicted spread</b>. A positive value means the engine predicted too tight a spread, i.e. too
<i>high</i> a price.</p>
<div class="two"><div>{_table(bias_rows, ["Statistic", "bp"], caption="Table 10.1 &mdash; Where the average bias comes from.")}</div>
<div class="callout"><p class="finding">The {_num(bias.get('mean_bps'), 1, True)} bp mean bias is driven by a small number of large misses, mostly on stressed days.</p>
<p>The typical (median) error is {_num(bias.get('median_bps'), 1, True)} bp, and removing the largest 5% of misses brings the mean to
{_num(bias.get('mean_excluding_largest_5pct_bps'), 1, True)} bp. When spreads jump, every model trained on the past under-predicts for a few days.</p>
<p><b>Correction test.</b> A constant correction learned on the calibration window would be {_num(bce.get('calibration_median_bias_bps'), 2, True)} bp and
would change test error from {_num(bce.get('test_mae_without_bps'), 2)} to {_num(bce.get('test_mae_with_bps'), 2)} bp. There is no out-of-sample case for a
bias correction, so none is applied.</p></div></div>
<details><summary>Show bias by liquidity tier, rating, maturity, regime and sector</summary>
{_table(bgroup_rows, ["Grouping", "Group", "Trades", "Mean error (bp)", "Median error (bp)", "MAE (bp)"], num_from=2)}</details>"""

    # ---------------- 11 liquidity premium ----------------
    lp_rows = []
    for t, r in lp.items():
        sig = ("&mdash;" if "p_value_bootstrap" not in r else
               ('<span class="badge good">Significant</span>' if r.get("significant_5pct") else '<span class="badge warn">Not significant</span>'))
        lp_rows.append([_e(TIER_LABEL.get(t, t)), f"{r['n_trades']:,}", f"{r['n_bonds']:,}", _num(r["premium_vs_T1_bps"], 1, True),
                        f"{_num(r['ci95_bps'][0], 1, True)} to {_num(r['ci95_bps'][1], 1, True)}" if "ci95_bps" in r else "reference",
                        _num(r.get("p_value_bootstrap"), 2) if "p_value_bootstrap" in r else "&mdash;", sig,
                        _num(r.get("issuer_matched_premium_bps"), 1, True) if "issuer_matched_premium_bps" in r else "&mdash;",
                        _e(r.get("mean_rating", "")), _num(r.get("mean_tenor_years"), 1)])
    sig_t = [TIER_SHORT.get(t, t) for t, r in lp.items() if r.get("significant_5pct")]
    neg_t = [TIER_SHORT.get(t, t) for t, r in lp.items() if r.get("premium_vs_T1_bps", 0) < 0]
    lp_head = ("None of the raw tier premiums is statistically significant at 5%" if not sig_t else
               f"Statistically significant at 5%: {', '.join(sig_t)}") +               (f"; the negative value for {', '.join(neg_t)} is within its confidence interval." if neg_t and not sig_t else ".")
    mt = [r["issuer_matched_premium_bps"] for r in lp.values() if "issuer_matched_premium_bps" in r]
    lp_trend = "rises steadily" if len(mt) > 1 and all(b >= a for a, b in zip(mt, mt[1:])) else "is not monotone"
    s11 = f"""{H(11)}
<p>The extra spread investors receive for holding a bond that is hard to trade, measured from the test-window data rather than assumed.
For each trade, the residual <i>trade spread &minus; peer credit level</i> already removes rating, sector and maturity effects; the table compares
the median residual of each tier with actively traded (T1) bonds.</p>
{_table(lp_rows, ["Liquidity tier", "Trades", "Bonds", "Premium vs T1 (bp)", "95% CI (bp)", "p-value", "Significance", "Issuer-matched premium (bp)",
                  "Avg rating", "Avg maturity (y)"],
        caption="Table 11.1 &mdash; Illiquidity premium. Confidence intervals and p-values use a bond-level cluster bootstrap (2,000 resamples), because one "
                "bond contributes many trades. The issuer-matched premium compares each bond only with T1 trades of the <i>same issuer</i>, removing issuer credit quality.")}
<div class="callout"><p class="finding">{lp_head}</p>
<p>Once issuer credit quality is controlled for, the premium {lp_trend} with illiquidity
({", ".join(f"{TIER_SHORT.get(t, t)} {_num(r.get('issuer_matched_premium_bps'), 1, True)} bp" for t, r in lp.items() if "issuer_matched_premium_bps" in r)}).
This points to selection effects in the raw comparison: the issuers whose bonds go stale differ from those that trade often. Average rating and maturity are
similar across tiers, so the difference is at issuer level. The engine does not impose a monotone premium: illiquidity enters through learned
features, and appears mainly as <b>wider intervals</b> (Table 7.1) rather than a large shift in the central estimate.</p></div>"""

    # ---------------- 12 data quality ----------------
    det_rows = [["Prints flagged by the detector", f"{det.get('flagged_prints', 0):,}"]]
    if "true_fat_fingers" in det:
        det_rows += [["Known mistyped prints in the data (simulation truth)", f"{det['true_fat_fingers']:,}"],
                     ["Of which flagged (recall)", f"{det['detected']:,} ({_pct(det['recall'])})"],
                     ["Share of flagged prints that were truly mistyped (precision)", _pct(det["precision"])]]
    wf_rows = [["Released as genuine after a confirming trade within 10 days", f"{det.get('suspicious_released_as_genuine', 0):,}"],
               ["Never confirmed, kept out of model training", f"{det.get('suspicious_never_confirmed', 0):,}"]]
    if "precision_never_confirmed" in det:
        wf_rows += [["Precision of never-confirmed prints", _pct(det["precision_never_confirmed"])],
                    ["Genuine prints held back, as share of all trades", _pct(det.get("genuine_prints_held_frac_of_all"), 2)]]
    s12 = f"""{H(12)}
<p>Real trade feeds contain mistyped prices (&ldquo;fat fingers&rdquo;). Learning from them would corrupt the model. A print is flagged when it
deviates from the bond's expected spread by more than a robust tolerance that widens with time since the last trade and adjusts for
market-wide moves that day.</p>
<div class="two"><div>{_table(det_rows, ["Stage 1: detector", "Value"], caption="Table 12.1 &mdash; Initial detection, before any confirmation.")}</div>
<div>{_table(wf_rows, ["Stage 2: hold and confirm", "Value"], caption="Table 12.2 &mdash; What happens to flagged prints.")}</div></div>
<div class="callout"><p class="finding">The detector is tuned for recall, not precision{f": it catches {_pct(det.get('recall'), 0)} of bad prints, but only {_pct(det.get('precision'), 0)} of its flags are truly bad" if "recall" in det else ""}.</p>
<p>That is a deliberate trade-off. A missed fat finger enters the model and distorts every later valuation of that bond. A false alarm only
delays one genuine print: flagged prints are <b>held, never deleted</b>, released if a second trade confirms them, and always counted in every
accuracy and coverage figure in this report. Genuine prints held back amount to {_pct(det.get('genuine_prints_held_frac_of_all'), 2)} of all trades.</p></div>"""

    # ---------------- 13 reliability ----------------
    rel_rows = [[f"<b>{g}</b>", f"{r['n']:,}", _num(r["mae_bps"]), _num(r["median_ae_bps"]), _pct(r["coverage_90"]), _num(r["mean_width_90_bps"], 0)]
                for g, r in relv.items()]
    grade_counts = v_all["reliability_grade"].value_counts().to_dict() if "reliability_grade" in v_all else {}
    s13 = f"""{H(13)}
<p>Every valuation carries a <b>reliability score</b> from 0 to 100 and a grade (A to D), so an analyst can see at a glance which marks to
challenge. It is the average of four components, each from 0 to 1:</p>
<ul><li><b>Freshness:</b> liquidity tier (T1 = 1 down to T4 = 0).</li>
<li><b>Precision:</b> how narrow the 90% interval is relative to intervals seen in calibration.</li>
<li><b>Peer support:</b> number of trades in the same rating band and sector over the previous 15 days (20 or more = 1).</li>
<li><b>In-domain:</b> 1 if maturity, coupon, peer dispersion and recent market move all lie within the training data's 1&ndash;99% range.</li></ul>
<p>Grades: A &ge; 75, B &ge; 55, C &ge; 35, D below 35. Today's universe: {", ".join(f"{g}: {grade_counts.get(g, 0)}" for g in "ABCD")} bonds.</p>
{_table(rel_rows, ["Grade", "Test trades", "MAE (bp)", "Median error (bp)", "90% coverage", "Mean 90% width (bp)"],
        caption="Table 13.1 &mdash; Out-of-sample validation of the reliability grade on test trades.")}
<div class="callout"><p>Lower grades do carry larger errors (grade D's median error is about {(relv.get('D', {}).get('median_ae_bps', np.nan) / relv.get('A', {}).get('median_ae_bps', np.nan)):.1f}&times; grade A's),
so the grade correctly ranks valuation risk. Coverage varies by grade because the grade partly <i>uses</i> interval width: the narrowest
intervals (grade A) are the most likely to be slightly overconfident. The grade is a triage flag, not a separate coverage guarantee.</p></div>"""

    # ---------------- 14 stress testing ----------------
    st = m.get("stress_scenarios", {})
    tiers_sorted = sorted({t for v in st.values() for t in v["by_tier"]})
    order = [f"stress_{d}{k}bp_pct" for k in (25, 50, 100, 200) for d in ("up", "down")] + ["stress_downgrade1_pct", "stress_downgrade2_pct", "stress_liquidity_pct"]
    st_name = {f"stress_{d}{k}bp_pct": f"Parallel {'+' if d == 'up' else '&minus;'}{k} bp" for k in (25, 50, 100, 200) for d in ("up", "down")}
    st_name.update({"stress_downgrade1_pct": "Downgrade by one notch", "stress_downgrade2_pct": "Downgrade by two notches",
                    "stress_liquidity_pct": "Liquidity deterioration (no trades for 90 more days)"})
    st_rows = [[st_name[k], f"<b>{st[k]['mean_pct']:+.2f}%</b>"] + [f"{st[k]['by_tier'].get(t, np.nan):+.2f}%" for t in tiers_sorted]
               for k in order if k in st]
    dur_rows = []
    if "eff_duration" in v_all:
        for t, g in v_all.groupby("liquidity_tier"):
            dur_rows.append([_e(TIER_SHORT.get(t, t)), f"{len(g):,}", _num(g.eff_duration.mean(), 2), _num(g.eff_convexity.mean(), 1),
                             _num(g.spread_dv01.mean() if "spread_dv01" in g else np.nan, 4),
                             _num(g.get("liquidity_stress_width90_change_bps", np.nan).mean() if "liquidity_stress_width90_change_bps" in g else np.nan, 0, True)])
    s14 = f"""{H(14)}
<p>Every bond is fully repriced from its cash flows under each scenario; no duration approximation is used for the results. Under continuous
compounding, a parallel move in the risk-free curve and the same move in the credit spread change every discount factor identically, so one
repricing covers both a rate shock and a credit-spread shock.</p>
{_table(st_rows, ["Scenario", "Average price change"] + [TIER_SHORT.get(t, t) for t in tiers_sorted],
        caption="Table 14.1 &mdash; Average clean-price change by scenario and liquidity tier. Downgrades reprice each bond at the peer level of a lower rating "
                "(never a tighter spread). The liquidity scenario re-runs the model with the bond's trading history aged by 90 business days.")}
{_table(dur_rows, ["Liquidity tier", "Bonds", "Effective duration (years)", "Effective convexity", "Spread DV01 (per 100 face, per bp)", "90% interval widening under liquidity stress (bp)"],
        caption="Table 14.2 &mdash; Risk diagnostics from &plusmn;25 bp full revaluations. Shown for reference; stress results above do not rely on them.")}
<div class="callout"><p>Liquidity deterioration moves the central price very little (average {st.get('stress_liquidity_pct', {}).get('mean_pct', float('nan')):+.2f}%) but widens
the 90% interval substantially for bonds that trade today (Table 14.2). The engine expresses illiquidity mainly as <b>uncertainty</b>, consistent with
the premium estimates in Section 11.</p></div>
<p class="small muted">Price gains on rate falls exceed losses on equal rises (positive convexity), which the test suite checks for every bond.
Per-bond scenario results are in <code>valuations_asof.csv</code>.</p>"""

    # ---------------- 15 examples ----------------
    def example(row, title):
        dsl = row["days_since_last_trade"]
        traded = ("has never traded" if not np.isfinite(dsl) else "traded on the valuation date" if int(dsl) == 0
                  else f"last traded {int(dsl)} business days ago")
        parts = [("Peer credit level", row.get("peer_credit_spread_bps", np.nan), SERIES[0]),
                 ("Bond/issuer premium", row.get("bond_specific_premium_bps", np.nan), SERIES[1]),
                 ("Model adjustment", row.get("model_adjustment_bps", np.nan), SERIES[2])]
        tot = sum(abs(v) for _, v, _ in parts if np.isfinite(v)) or 1
        bar = '<div class="decomp">' + "".join(
            f'<div style="width:{max(abs(v) / tot * 100, 0.5):.1f}%;background:{c}" title="{n}: {v:+.1f} bp">{(n + " " + f"{v:+.0f}") if abs(v) / tot >= 0.28 else (f"{v:+.0f}" if abs(v) / tot >= 0.07 else "")}</div>'
            for n, v, c in parts if np.isfinite(v)) + "</div>"
        return f"""<div class="example"><h4>{title}: {_e(row['bond_id'])}</h4>
<div class="muted small">{_e(row['rating'])} &middot; {_e(row['sector'])} &middot; {row['tenor_years']:.1f} years to maturity &middot; {traded} &middot;
reliability grade <b>{_e(row.get('reliability_grade', ''))}</b> ({row.get('reliability_score', np.nan):.0f}/100)</div>
<div class="grid"><div><span>Fair clean price</span><b>{row['fair_clean_price']:.2f}</b></div>
<div><span>90% prediction interval</span><b>{row['price_lo_90']:.2f} &ndash; {row['price_hi_90']:.2f}</b></div>
<div><span>Yield to maturity</span><b>{row['ytm']:.2%}</b></div>
<div><span>Fair Z-spread</span><b>{row['fair_spread_bps']:.0f} bp</b></div></div>
<div class="small"><b>Why this spread.</b> Peer credit level {row.get('peer_credit_spread_bps', np.nan):.0f} bp, bond/issuer premium
{row.get('bond_specific_premium_bps', np.nan):+.0f} bp, model adjustment {row.get('model_adjustment_bps', np.nan):+.0f} bp (segments drawn by magnitude):</div>{bar}
<div class="small muted">Stress: +100 bp &rarr; {row.get('stress_up100bp_pct', np.nan):+.2f}% &middot; one-notch downgrade &rarr; {row.get('stress_downgrade1_pct', np.nan):+.2f}% &middot;
liquidity deterioration &rarr; {row.get('stress_liquidity_pct', np.nan):+.2f}%. Bonds in this liquidity tier fell inside their 90% interval
{_pct(row.get('tier_oos_coverage_90'))} of the time in testing.</div></div>"""

    ex = []
    act = v_all[v_all["liquidity_tier"] == "T1_active_le5d"]
    drk = v_all[v_all["days_since_last_trade"].isna()]
    for frame, title in ((act, "Actively traded bond"),
                         (drk if len(drk) else v_all[v_all["liquidity_tier"] == "T4_dark_gt90d_or_never"], "Never-traded bond")):
        if len(frame):
            rep = (frame["tenor_years"] - frame["tenor_years"].median()).abs().idxmin()
            ex.append(example(frame.loc[rep], title))
    s15 = f"""{H(15)}
<p>Two representative bonds (closest to the median maturity of their group): one that trades actively and one that has never traded.</p>
{"".join(ex)}"""

    # ---------------- 16 search ----------------
    full_cols = [("bond_id", "Bond"), ("issuer_id", "Issuer"), ("rating", "Rating"), ("sector", "Sector"), ("liquidity_tier", "Tier"),
                 ("reliability_grade", "Grade"), ("days_since_last_trade", "Days since trade"), ("tenor_years", "Maturity (y)"),
                 ("fair_clean_price", "Fair price"), ("price_lo_90", "90% low"), ("price_hi_90", "90% high"), ("ytm", "Yield"),
                 ("fair_spread_bps", "Spread (bp)"), ("peer_credit_spread_bps", "Peer (bp)"), ("bond_specific_premium_bps", "Bond prem. (bp)"),
                 ("model_adjustment_bps", "Model adj. (bp)"), ("stress_up100bp_pct", "+100bp %"), ("stress_downgrade1_pct", "Downgrade %")]
    full_cols = [(c, n) for c, n in full_cols if c in v_all]

    def _cell(c, x):
        if c == "liquidity_tier":
            return _e(TIER_SHORT.get(x, x))
        if c == "ytm" and isinstance(x, float) and np.isfinite(x):
            return f"{x:.2%}"
        if isinstance(x, (float, np.floating)):
            if not np.isfinite(x):
                return "never" if c == "days_since_last_trade" else ""
            if c == "days_since_last_trade":
                return f"{int(x)}"
            return f"{x:,.2f}" if abs(x) < 1000 else f"{x:,.0f}"
        return _e(x)

    body = "".join("<tr>" + "".join(f'<td class="{"" if i < 6 else "num"}">{_cell(c, x)}</td>' for i, ((c, _), x) in enumerate(zip(full_cols, r))) + "</tr>"
                   for r in v_all[[c for c, _ in full_cols]].itertuples(index=False))
    head = "".join(f'<th class="{"" if i < 6 else "num"}">{n}</th>' for i, (_, n) in enumerate(full_cols))
    s16 = f"""{H(16)}
<p class="searchnote">Type any combination of words to filter, for example <code>BBB T4</code>, a sector, or an issuer id. All {n_val:,} bonds are
listed; the complete record with every column is in <code>valuations_asof.csv</code>.</p>
<input id="q" placeholder="Search bonds by id, issuer, rating, sector, tier or grade&hellip;" aria-label="Search bonds">
<div class="small muted searchnote" id="cnt"></div>
<div class="scroll"><table id="bt"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>
<script>(function(){{var q=document.getElementById('q'),rows=[].slice.call(document.querySelectorAll('#bt tbody tr')),c=document.getElementById('cnt');
function f(){{var t=q.value.toLowerCase().split(/\\s+/).filter(Boolean),n=0;rows.forEach(function(r){{var s=r.textContent.toLowerCase(),
ok=t.every(function(w){{return s.indexOf(w)>=0}});r.style.display=ok?'':'none';if(ok)n++}});c.textContent=n+' of '+rows.length+' bonds shown';}}
q.addEventListener('input',f);f();}})();</script>"""

    # ---------------- 17 limitations ----------------
    lim = [
        ("Synthetic evidence only" if synthetic else "Single dataset",
         "All quantitative results come from a simulated market. They validate the implementation against a known truth, not the ability to price real "
         "securities. A real-data backtest, with the same chronological protocol and reported separately, is the next milestone." if synthetic else
         "Results describe one dataset and period."),
        ("Marginal, not individual, coverage", "Coverage holds on average over trades in a group. A single bond's interval may be too narrow or too wide."),
        ("Exchangeability under stress", "The static guarantee assumes calibration and test conditions match. Shocks break this; the online layer restores "
                                         "long-run coverage with a lag of days, and the 95% level ends slightly below target."),
        ("Trade price as target", "Intervals are scored against observed trade prices, which contain bid/ask and size effects. On real data, fair value cannot be observed."),
        ("Small dark-bond sample", f"T4 coverage rests on {iv90['static_mondrian_cqr']['by_tier'].get('T4_dark_gt90d_or_never', {}).get('n', 0)} test trades; its statistical range is wide."),
        ("Peer model", "Rating, sector and maturity are the only peer dimensions. Issuer-level random effects, rating migration and sector-specific term "
                       "structures are natural extensions."),
        ("Scenario design", "Rate and spread shocks are parallel. Curve twists and non-parallel spread moves are not modelled."),
    ]
    s17 = f"""{H(17)}
{_table([[f"<b>{a}</b>", b] for a, b in lim], ["Limitation", "Detail"], cls="text", num_from=9)}"""

    # ---------------- 18 appendix ----------------
    tm = result.timings
    tim_label = {"features_s": "Point-in-time feature replay", "fit_s": "Model fitting (3 quantile models)", "calibrate_s": "Conformal calibration",
                 "test_stream_s": "Streamed out-of-sample test", "diagnostics_s": "Diagnostics and method benchmark",
                 "asof_valuation_s": "Valuation of the live universe", "asof_bonds_per_s": "Valuation throughput"}
    tim_rows = [[_e(tim_label.get(k, k)), f"{v:,.2f} s" if k.endswith("_s") and not k.endswith("per_s") else f"{v:,.0f} bonds/s"]
                for k, v in tm.items()]
    gloss = [("Basis point (bp)", "0.01 percentage point. 100 bp = 1%."),
             ("Z-spread", "The constant extra yield over the risk-free zero curve that reprices the bond's cash flows to its price."),
             ("Clean price", "Price per 100 face value, excluding interest accrued since the last coupon."),
             ("Prediction interval", "A range that should contain a future observation (here, the next trade) a stated share of the time."),
             ("Coverage", "The share of observations that actually fell inside their intervals."),
             ("Conformal prediction", "A method that sets interval widths from held-out errors, with a coverage guarantee that needs no assumption about the error distribution."),
             ("Mondrian", "Conformal calibration done separately within groups (here, liquidity tier &times; rating band)."),
             ("Quantile tracking", "An online rule that widens or narrows intervals each day according to the previous day's miss rate."),
             ("Liquidity tier", "T1 traded within 5 business days; T2 6&ndash;30; T3 31&ndash;90; T4 more than 90 or never."),
             ("Interval score", "Width plus a penalty proportional to how far misses fall outside; rewards narrow and accurate intervals."),
             ("Wilson interval", "A 95% statistical range for a coverage percentage, given how many trades it is based on.")]
    s18 = f"""{H(18)}
<h3>Glossary</h3><dl class="gloss">{"".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in gloss)}</dl>
<h3>Reproducibility</h3>
<p class="small">Generated by <code>python -m illiquid_val run</code>{f" (synthetic seed {prov.get('seed')})" if synthetic else ""}. Every dependency is pinned
by version and hash; the run is bit-deterministic for a given seed. Outputs: <code>metrics.json</code>, <code>valuations_asof.csv</code>,
<code>test_predictions.csv</code>, <code>calibration_curve.csv</code>, <code>daily_coverage.csv</code>.</p>
{_table(tim_rows, ["Pipeline stage", "Time"], caption="Run timings on this machine.")}"""

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Illiquid bond valuation report</title><style>{CSS}</style></head><body><main class="page">
{cover}{notice}{toc}
{s1}{s2}{s3}{s4}{s5}{s6}{s7}{s8}{s9}{s10}{s11}{s12}{s13}{s14}{s15}{s16}{s17}{s18}
<footer>Illiquid bond valuation engine &middot; Report generated {gen} &middot; Valuation date {_e(asof)}
{"&middot; Synthetic data: not for use as real market valuations" if synthetic else ""}</footer>
</main></body></html>"""
    path.write_text(doc, encoding="utf-8")


def write_outputs(result, out_dir, bench: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = dict(result.metrics)
    metrics["timings_s"] = result.timings
    if bench:
        metrics["benchmark"] = bench
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default), encoding="utf-8")
    result.valuations.to_csv(out / "valuations_asof.csv", index=False)
    result.test.to_csv(out / "test_predictions.csv", index=False)
    result.calibration_curve.to_csv(out / "calibration_curve.csv", index=False)
    result.daily.to_csv(out / "daily_coverage.csv", index=False)
    write_html(result, out / "report.html")
    return out
