#!/usr/bin/env python
"""Value of speed for the penny (queue priority) model, and how much it depends on the queue model.

For each ticker, maker fee and queue model ("power", "first", "last"; see
hftmodel/backtest.py), the penny first-in-queue-only model (the CPU trader's model, no
overlays) is backtested out of sample (13:15-15:55, same windows as bench_models.py)
across a ROUND-TRIP latency sweep.

    value_of_speed_$ = PnL(1 us) - PnL(latency)

Break-even latency is where PnL crosses zero, interpolated linearly in log10(latency)
between sweep points (the sweep is roughly log-spaced).

    python bench/speed_value.py --data data/lobster
Writes output/speed_value/{results.csv, breakeven.csv}.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))
import bench_models as bm  # noqa: E402

PENNY = "5 penny, first-in-queue only"
QUEUE_MODELS = ("power", "first", "last")


def breakeven(lats, pnls):
    """First latency where PnL goes from > 0 to <= 0, interpolated in log latency."""
    if pnls[0] <= 0:
        return None, "never positive (loses at the fastest latency)"
    for (l0, p0), (l1, p1) in zip(zip(lats, pnls), zip(lats[1:], pnls[1:])):
        if p1 <= 0 < p0:
            x0, x1 = math.log10(l0), math.log10(l1)
            x = x0 + (x1 - x0) * p0 / (p0 - p1)
            n_cross = sum(1 for a, b in zip(pnls, pnls[1:]) if (a > 0) != (b > 0))
            note = "" if n_cross == 1 else f"PnL crosses zero {n_cross} times; first crossing"
            return round(10 ** x, 1), note
    return None, f"stays positive through {lats[-1]:g} us"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/lobster")
    ap.add_argument("--tickers", nargs="+", default=["INTC", "MSFT"])
    ap.add_argument("--lat-us", type=float, nargs="+", default=[1, 5, 10, 50, 100, 500, 1000, 2000, 5000])
    ap.add_argument("--maker-fees", type=float, nargs="+", default=[0.0, -0.002])
    ap.add_argument("--out", default="output/speed_value")
    a = ap.parse_args()
    lats = sorted(a.lat_us)
    os.makedirs(a.out, exist_ok=True)

    rows, be_rows = [], []
    for ticker in a.tickers:
        day = bm.load(SimpleNamespace(synthetic=False, data=a.data, ticker=ticker))
        wc, _, wt = bm.windows(day, False)
        c = bm.calibrate(day.slice_time(*wc))
        test = day.slice_time(*wt)
        spec = bm.models(c, wt[1], 0.5, 0.5)[PENNY]
        print(f"{ticker}: test {len(test):,} messages, sigma={c['sigma']:.3f}")
        for fee in a.maker_fees:
            for qm in QUEUE_MODELS:
                s = dict(spec, cfg_kw={**spec["cfg_kw"], "queue_model": qm})
                res = [bm.summ(bm.run_model(s, test, L, c["sigma"], fee), test) for L in lats]
                pnls = [r["pnl_$"] for r in res]
                for L, r in zip(lats, res):
                    rows.append({"ticker": ticker, "maker_fee": fee, "queue_model": qm, "latency_us_rt": L,
                                 "pnl_$": round(r["pnl_$"], 2), "fills": r["fills"],
                                 "pct_first_in_queue": r["pct_first_in_queue"], "markout_1s": r["markout_1s"],
                                 "value_of_speed_$": round(pnls[0] - r["pnl_$"], 2)})
                be, note = breakeven(lats, pnls)
                be_rows.append({"ticker": ticker, "maker_fee": fee, "queue_model": qm,
                                "pnl_1us_$": round(pnls[0], 2), "pnl_slowest_$": round(pnls[-1], 2),
                                "value_of_speed_at_slowest_$": round(pnls[0] - pnls[-1], 2),
                                "breakeven_latency_us": be, "note": note})
                print(f"  fee {fee:+.3f} {qm:5s} " + " ".join(f"{p:8.2f}" for p in pnls)
                      + f"   breakeven {be if be is not None else '-'} {note}")

    bm.write_csv(os.path.join(a.out, "results.csv"), rows)
    bm.write_csv(os.path.join(a.out, "breakeven.csv"), be_rows)
    print("->", a.out)


if __name__ == "__main__":
    main()
