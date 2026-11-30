#!/usr/bin/env python
"""Benchmark harness: every implemented model, two kinds of numbers.

1. Strategy metrics: out-of-sample backtest of each model across a latency sweep
   (PnL, fills, markouts, % fills where we were first in the queue).
2. Compute metrics: decision latency of each quote kernel per book update, as a
   numba-compiled function and as plain Python (the "before optimization" number).

Windows (as in scripts/edges.py): calibrate 09:35-10:35, select overlay params 10:35-13:15,
report 13:15-15:55. On synthetic data the same split is applied by fraction of the session.

    python bench/bench_models.py --synthetic
    python bench/bench_models.py --data data/lobster --ticker INTC
    python bench/bench_models.py --data data/lobster --ticker MSFT --lat-us 1 50 1000 --maker-fee -0.002

Latency values are ROUND-TRIP microseconds (feed + order, split evenly), matching edges.py.
Writes output/bench/<ticker>/{strategy.csv, compute.csv, report.json}.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from hftmodel import backtest as bt  # noqa: E402
from hftmodel import calibration, combined, cst, lobster, metrics, strategy, synthetic  # noqa: E402
from hftmodel.lobster import DUMMY_ASK, DUMMY_BID  # noqa: E402

M = 60_000_000_000


# ---------------------------------------------------------------- data + windows
def load(a):
    if a.synthetic:
        return synthetic.simulate(a.events, seed=11)
    pairs = lobster.find_files(a.data, a.ticker)
    if not pairs:
        sys.exit(f"no LOBSTER files for {a.ticker!r} under {a.data} (see scripts/download_lobster_sample.sh)")
    return lobster.load(*pairs[0])


def windows(day, synthetic_split, spy=None):
    if spy is not None:
        # SPY sample covers 09:30-10:30 only: calibrate+select on the first half, report the second
        # (same split as scripts/experiment_defend.py). Calibration and selection share a window here.
        t0, t1 = spy.ts[0] + 5 * M, spy.ts[-1] - 5_000_000_000
        tm = t0 + (t1 - t0) // 2
        return (t0, tm), (t0, tm), (tm, t1)
    if synthetic_split:
        t0, t1 = int(day.ts[0]), int(day.ts[-1])
        span = t1 - t0
        a, b = t0 + int(0.25 * span), t0 + int(0.60 * span)
        return (t0, a), (a, b), (b, t1)
    t0 = day.ts[0] + 5 * M
    return (t0, t0 + 60 * M), (t0 + 60 * M, t0 + 220 * M), (t0 + 220 * M, day.ts[-1] - 5 * M)


def calibrate(cal):
    sigma = calibration.estimate_sigma(cal)
    k = calibration.estimate_intensity(cal).k
    cstp = calibration.estimate_cst(cal)
    p_up = cst.prob_up_table(cstp.lam[0], cstp.mu, cstp.theta[0], strategy.NQ_FX)
    return {"sigma": sigma, "k": k, "unit": cstp.S_l, "p_up": p_up}


# ---------------------------------------------------------------- model registry
def models(c, t_end, alpha, gate, spy_mode=False):
    """name -> dict(kernel, fp, ip, lut_f, lut_i, cfg_kw, overlay). Mirrors Lucas's experiments."""
    base = dict(gamma=0.02, k=c["k"], sigma=c["sigma"], tau=10.0, t_end_ns=int(t_end), unit=c["unit"], max_pos=5)
    p_as = strategy.ASParams(**base)
    p_cst = strategy.ASParams(**base, alpha=alpha)
    p_gate = strategy.ASParams(**base, alpha=alpha, gate=gate)
    ip, lut_i = strategy.fixed_point_params(p_gate, c["p_up"])
    flat = np.full((2, 2), 0.5)
    m = {
        "1 AS baseline": dict(kernel=strategy.as_cst_quote, fp=p_as.fp(), lut_f=c["p_up"]),
        "2 AS+CST skew": dict(kernel=strategy.as_cst_quote, fp=p_cst.fp(), lut_f=c["p_up"]),
        "3 AS+CST+gate": dict(kernel=strategy.as_cst_quote, fp=p_gate.fp(), lut_f=c["p_up"]),
        "4 AS+CST+gate fixed-point (FPGA)": dict(kernel=strategy.as_cst_quote_fx, fp=p_gate.fp(), ip=ip, lut_i=lut_i),
        "5 penny, first-in-queue only": dict(kernel=strategy.penny_quote, fp=p_as.fp(), lut_f=flat,
                                             cfg_kw={"join_queue": False}),
        "6 penny, joins queues (control)": dict(kernel=strategy.penny_quote, fp=p_as.fp(), lut_f=flat),
        "7a AS + flow defend": dict(kernel=strategy.as_cst_quote, fp=p_as.fp(), lut_f=c["p_up"], overlay="flow"),
        "7b penny first-only + flow defend": dict(kernel=strategy.penny_quote, fp=p_as.fp(), lut_f=flat,
                                                  cfg_kw={"join_queue": False}, overlay="flow"),
    }
    if spy_mode:
        penny = dict(kernel=strategy.penny_quote, fp=p_as.fp(), lut_f=flat, cfg_kw={"join_queue": False})
        m["8a penny first-only + SPY defend"] = dict(penny, overlay="spy")
        m["8 COMBINED penny + flow + SPY"] = dict(penny, overlay="flow+spy")
    for v in m.values():
        v.setdefault("ip", None)
        v.setdefault("lut_f", None)
        v.setdefault("lut_i", None)
        v.setdefault("cfg_kw", {})
        v.setdefault("overlay", None)
    return m


def run_model(spec, day, lat_us, sigma0, maker_fee, ext=None):
    one_way = int(lat_us * 500)
    cfg = bt.BacktestConfig(feed_latency_ns=one_way, order_latency_ns=one_way, sigma0=sigma0,
                            maker_fee=maker_fee, **spec["cfg_kw"])
    return bt.run(day, spec["kernel"], spec["fp"], ip=spec["ip"], lut_f=spec["lut_f"], lut_i=spec["lut_i"],
                  cfg=cfg, ext=ext)


def summ(res, day):
    s = metrics.summarize(res, day)
    mk = s.get("markout_ticks", {})
    first = float(np.mean(res.fills["ahead0"] == 0)) * 100 if len(res.fills["t"]) else float("nan")
    return {"pnl_$": s["pnl_liquidated_$"], "fills": s["fills"], "pnl_per_share_$": s["pnl_per_share_$"],
            "markout_0s": mk.get("0s"), "markout_1s": mk.get("1s"), "markout_10s": mk.get("10s"),
            "pct_first_in_queue": round(first, 1), "order_to_fill": s["order_to_fill"],
            "max_drawdown_$": s["max_drawdown_$"], "sharpe_per_min": s["sharpe_per_minute"]}


def select_overlay(spec, val, spy, sigma0, maker_fee, lat_us, cache):
    """Grid-search each defence on the selection window (validation PnL at lat_us).

    Flow and SPY are selected separately; the combined model reuses both picks (no joint search,
    so it carries no extra fitting). Picks are cached per kernel+defence.
    """
    kinds = spec["overlay"].split("+")
    p = combined.PennyDefendParams(flow_window_ms=None, spy_window_ms=None)
    for kind in kinds:
        key = (spec["kernel"].py_func.__name__, spec["cfg_kw"].get("join_queue", True), kind)
        if key not in cache:
            best = None
            grid = combined.FLOW_GRID if kind == "flow" else combined.SPY_GRID
            for g in grid:
                q = (combined.PennyDefendParams(flow_window_ms=g[0], flow_net=g[1], spy_window_ms=None) if kind == "flow"
                     else combined.PennyDefendParams(flow_window_ms=None, spy_window_ms=g[0], spy_k=g[1], spy_hold_ms=g[2]))
                d, ext = combined.build(val, q, spy)
                pnl = run_model(spec, d, lat_us, sigma0, maker_fee, ext).pnl_liquidated
                if best is None or pnl > best[0]:
                    best = (pnl, g)
            cache[key] = best[1]
        g = cache[key]
        if kind == "flow":
            p.flow_window_ms, p.flow_net = g
        else:
            p.spy_window_ms, p.spy_k, p.spy_hold_ms = g
    return p


# ---------------------------------------------------------------- compute benchmark
@njit(cache=False)
def _time_loop(kernel, bb, ba, bq, aq, inv, fp, ip, lut_f, lut_i):
    acc = 0
    for i in range(bb.shape[0]):
        b, a = kernel(0, bb[i], ba[i], bq[i], aq[i], inv[i], 1.0, fp, ip, lut_f, lut_i)
        acc += b ^ a
    return acc


def book_states(day, n, seed=0):
    ok = (day.bid_px[:, 0] != DUMMY_BID) & (day.ask_px[:, 0] != DUMMY_ASK)
    idx = np.flatnonzero(ok)
    if len(idx) > n:
        idx = idx[np.linspace(0, len(idx) - 1, n).astype(np.int64)]
    rng = np.random.default_rng(seed)
    bb = (day.bid_px[idx, 0] // day.tick).astype(np.int64)
    ba = (day.ask_px[idx, 0] // day.tick).astype(np.int64)
    bq = day.bid_sz[idx, 0].astype(np.int64)
    aq = day.ask_sz[idx, 0].astype(np.int64)
    inv = rng.integers(-6, 7, len(idx)).astype(np.int64)
    return bb, ba, bq, aq, inv


def compute_bench(name, spec, states, reps, py_n):
    ip = np.zeros(1, np.int64) if spec["ip"] is None else spec["ip"].astype(np.int64)
    lut_f = np.full((2, 2), 0.5) if spec["lut_f"] is None else spec["lut_f"].astype(np.float64)
    lut_i = np.zeros((2, 2), np.int64) if spec["lut_i"] is None else spec["lut_i"].astype(np.int64)
    fp = spec["fp"].astype(np.float64)
    args = (fp, ip, lut_f, lut_i)
    _time_loop(spec["kernel"], *[s[:10] for s in states], *args)  # compile
    n = len(states[0])
    ts = []
    for _ in range(reps):
        t = time.perf_counter_ns()
        _time_loop(spec["kernel"], *states, *args)
        ts.append((time.perf_counter_ns() - t) / n)
    py = spec["kernel"].py_func
    m = min(py_n, n)
    t = time.perf_counter_ns()
    for i in range(m):
        py(0, int(states[0][i]), int(states[1][i]), int(states[2][i]), int(states[3][i]), int(states[4][i]), 1.0,
           fp, ip, lut_f, lut_i)
    py_ns = (time.perf_counter_ns() - t) / m
    return {"model": name, "numba_ns_per_quote_median": round(float(np.median(ts)), 2),
            "numba_ns_per_quote_min": round(float(np.min(ts)), 2), "python_ns_per_quote": round(py_ns, 1),
            "speedup_vs_python": round(py_ns / float(np.median(ts)), 1), "n_states": n}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data")
    src.add_argument("--synthetic", action="store_true")
    ap.add_argument("--ticker")
    ap.add_argument("--spy", action="store_true",
                    help="evaluate on the SPY sample hour (09:35-10:30) and add the SPY / combined models")
    ap.add_argument("--events", type=int, default=400_000)
    ap.add_argument("--lat-us", type=float, nargs="+", default=[1, 10, 50, 100, 500, 1000, 5000])
    ap.add_argument("--alpha", type=float, default=0.5, help="CST skew strength (ticks)")
    ap.add_argument("--gate", type=float, default=0.5, help="imbalance gate threshold")
    ap.add_argument("--maker-fee", type=float, default=0.0, help="$/share; -0.002 = Lucas's rebate assumption")
    ap.add_argument("--models", nargs="*", help="substrings to select models (default: all)")
    ap.add_argument("--skip-strategy", action="store_true")
    ap.add_argument("--skip-compute", action="store_true")
    ap.add_argument("--compute-states", type=int, default=1_000_000)
    ap.add_argument("--compute-reps", type=int, default=7)
    ap.add_argument("--py-states", type=int, default=50_000)
    ap.add_argument("--out", default="output/bench")
    a = ap.parse_args()

    day = load(a)
    spy = None
    if a.spy:
        if a.synthetic:
            sys.exit("--spy needs --data")
        spy = lobster.load(*lobster.find_files(a.data, "SPY")[0], max_levels=1)
    wc, wv, wt = windows(day, a.synthetic, spy)
    cal, val, test = day.slice_time(*wc), day.slice_time(*wv), day.slice_time(*wt)
    c = calibrate(cal)
    print(f"{day.ticker} {day.date}: cal {len(cal):,} / val {len(val):,} / test {len(test):,} messages; "
          f"sigma={c['sigma']:.3f} k={c['k']:.3f} unit={c['unit']:.0f}")
    reg = models(c, wt[1], a.alpha, a.gate, spy_mode=a.spy)
    if a.models:
        reg = {k: v for k, v in reg.items() if any(s.lower() in k.lower() for s in a.models)}
    out_dir = os.path.join(a.out, str(day.ticker) + ("_spyhour" if a.spy else ""))
    os.makedirs(out_dir, exist_ok=True)
    report = {"ticker": day.ticker, "date": str(day.date), "args": vars(a),
              "calibration": {k: (round(float(v), 4) if np.isscalar(v) else None) for k, v in c.items() if k != "p_up"}}

    if not a.skip_strategy:
        rows, cache = [], {}
        for name, spec in reg.items():
            ext_test, day_test = None, test
            if spec["overlay"]:
                p = select_overlay(spec, val, spy, c["sigma"], a.maker_fee, 50, cache)
                spec["overlay_params"] = p.as_dict()
                day_test, ext_test = combined.build(test, p, spy)
            for L in a.lat_us:
                t = time.perf_counter()
                s = summ(run_model(spec, day_test, L, c["sigma"], a.maker_fee, ext_test), day_test)
                rows.append({"model": name, "latency_us_rt": L, **s, "backtest_s": round(time.perf_counter() - t, 2)})
                print(f"  {name:36s} {L:>7g}us  pnl {s['pnl_$']:9.2f}  fills {s['fills']:5d}  "
                      f"mk1s {s['markout_1s'] if s['markout_1s'] is not None else float('nan'):+.2f}  "
                      f"first {s['pct_first_in_queue']:5.1f}%")
        write_csv(os.path.join(out_dir, "strategy.csv"), rows)
        report["strategy"] = rows
        report["overlays"] = {k: v.get("overlay_params") for k, v in reg.items() if v["overlay"]}

    if not a.skip_compute:
        states = book_states(test, a.compute_states)
        rows = []
        for name, spec in reg.items():
            if spec["overlay"]:      # overlays reuse a kernel; the signal itself is precomputed
                continue
            r = compute_bench(name, spec, states, a.compute_reps, a.py_states)
            rows.append(r)
            print(f"  {name:36s} numba {r['numba_ns_per_quote_median']:7.2f} ns/quote   "
                  f"python {r['python_ns_per_quote']:9.1f} ns/quote   x{r['speedup_vs_python']}")
        write_csv(os.path.join(out_dir, "compute.csv"), rows)
        report["compute"] = rows

    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    print("->", out_dir)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
