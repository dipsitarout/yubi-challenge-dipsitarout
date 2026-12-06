"""Command line entry point.

    python -m illiquid_val run                      # generate sample data, value, evaluate, report
    python -m illiquid_val run --data-dir my_data   # bring your own out-of-sample data
    python -m illiquid_val generate --seed 7 --out data/seed7
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from .data.io import SchemaError, load_market
from .data.synthetic import SimConfig, generate, write_dataset
from .evaluation.benchmark import pricing_kernel, single_bond_latency
from .evaluation.report import write_outputs
from .pipeline import PipelineConfig, run_pipeline


def _summary(result, bench, elapsed: float) -> str:
    m = result.metrics
    lines = ["", "=" * 78, "ILLIQUID BOND VALUATION - SUMMARY", "=" * 78]
    u, s = m["universe"], m["splits"]
    lines.append(f"universe: {u['bonds']} bonds x {u['days']} days | train/calib/test trades: "
                 f"{s['n_train']}/{s['n_calib']}/{s['n_test']} | as-of {u['asof']}: {u['asof_bonds_valued']} bonds valued")
    lines.append(f"data quality: {m['data_quality'].get('rejections', {})}")
    lines.append("")
    lines.append(f"{'level':>6} {'gaussian':>9} {'static':>8} {'online':>8} {'med.width':>10} {'unbnd':>6} {'latent FV':>10}  per-tier online coverage")
    for k, iv in m["intervals"].items():
        tiers = " ".join(f"{t[:2]}={v['coverage']:.3f}" for t, v in iv["adaptive_online"]["by_tier"].items())
        lines.append(f"{k + '%':>6} {iv['baseline_gaussian_homoskedastic']['coverage']:>9.3f} "
                     f"{iv['static_mondrian_cqr']['coverage']:>8.3f} {iv['adaptive_online']['coverage']:>8.3f} "
                     f"{iv['adaptive_online']['median_width_bps']:>8.1f}bp {iv['adaptive_online']['unbounded_frac']:>6.1%} {iv.get('latent_fair_value_coverage', float('nan')):>10.3f}  {tiers}")
    lines.append("")
    for k, v in m["point_bps_vs_trade_spread"].items():
        lines.append(f"  {k:<28} MAE {v['mae']:7.2f}bp  median {v['median_ae']:6.2f}bp  RMSE {v['rmse']:7.2f}bp")
    w = m["worst_10d_rolling_coverage_90"]
    lines.append(f"\nworst rolling-10d coverage @90%: static {w["static"]:.3f} vs online {w['online']:.3f}")
    if bench:
        k = bench["pricing_kernel"]
        lat = bench["single_bond_latency"]
        lines.append(f"pricing kernel: {k['price_from_spread_per_s']:,.0f} prices/s, {k['spread_from_price_per_s']:,.0f} "
                     f"spread solves/s, x{k['vectorised_speedup_vs_scalar']:.0f} vs scalar; single-bond valuation "
                     f"p50 {lat['p50_us']:.0f}us p99 {lat['p99_us']:.0f}us")
    lines.append(f"total wall time: {elapsed:.1f}s")
    lines.append("=" * 78)
    return "\n".join(lines)


def cmd_run(a) -> int:
    start = time.perf_counter()
    out = Path(a.out)
    if a.data_dir:
        data_dir = Path(a.data_dir)
    else:
        data_dir = out / "sample_data"
        cfg = SimConfig(seed=a.seed, n_issuers=int(SimConfig.n_issuers * a.scale),
                        stress_events=() if a.calm else SimConfig.stress_events)
        print(f"[1/4] generating synthetic market (seed={a.seed}, scale={a.scale}, calm={a.calm}) -> {data_dir}")
        write_dataset(generate(cfg), data_dir)
    print(f"[2/4] loading + validating {data_dir}")
    market = load_market(data_dir)
    print(f"[3/4] features -> quantile GBM -> Mondrian CQR -> streamed online-calibrated test -> as-of valuation")
    pcfg = replace(PipelineConfig(), random_state=a.seed)
    result = run_pipeline(market, pcfg)
    bench = None
    if not a.no_bench:
        bench = {"pricing_kernel": pricing_kernel(market), "single_bond_latency": single_bond_latency(market, result)}
    if a.data_dir:
        result.metrics["provenance"] = {"kind": "user_supplied", "path": str(data_dir), "synthetic": False}
    else:
        result.metrics["provenance"] = {
            "kind": "synthetic", "synthetic": True, "generator": "illiquid_val.data.synthetic",
            "seed": a.seed, "scale": a.scale, "stress_events": not a.calm,
            "note": ("Simulated market: issuer credit processes, sector moves, stress shocks, sparse heavy-tailed trading, "
                     "noise, fat-finger prints and malformed rows. The latent fair value is known, so accuracy against "
                     "true value can be measured, which real data cannot provide. Results describe this simulated market; "
                     "the same code runs on real data via --data-dir.")}
    print(f"[4/4] writing artefacts -> {out}")
    write_outputs(result, out, bench)
    print(_summary(result, bench, time.perf_counter() - start))
    print(f"\nreport: {out / 'report.html'}\nvaluations: {out / 'valuations_asof.csv'}\nmetrics: {out / 'metrics.json'}")
    return 0


def cmd_generate(a) -> int:
    write_dataset(generate(SimConfig(seed=a.seed, n_issuers=int(SimConfig.n_issuers * a.scale))), a.out)
    print(f"wrote dataset to {a.out}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="illiquid_val", description="Illiquid bond valuation with calibrated uncertainty")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="end-to-end run")
    r.add_argument("--data-dir", help="directory with bonds.csv, trades.csv, govt_curve.csv (optional truth_*.csv)")
    r.add_argument("--out", default="out")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--scale", type=float, default=1.0, help="universe size multiplier for synthetic data")
    r.add_argument("--calm", action="store_true", help="control run: no stress regimes (exchangeable test window)")
    r.add_argument("--no-bench", action="store_true")
    r.set_defaults(fn=cmd_run)
    g = sub.add_parser("generate", help="write a synthetic dataset")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--scale", type=float, default=1.0)
    g.set_defaults(fn=cmd_generate)
    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except SchemaError as e:
        print(f"input error: {e}", file=sys.stderr)
        return 2
