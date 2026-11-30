#!/usr/bin/env python
"""Exports book states + every quote kernel's expected output for the C++ kernel benchmark.

    python bench/export_kernel_vectors.py --data data/lobster --ticker INTC
    exchange/build-linux/kernel_bench output/kernel_vectors/INTC

Uses the same calibration, windows and parameters as bench/bench_models.py (test window states).
Files (little-endian, raw):
  states.bin     int64 n, then int64 bb[n], ba[n], bq[n], aq[n], inv[n]   (ticks, shares, lots)
  penny.bin      float64 fp[11],                       int64 bid[n], ask[n]
  as_float.bin   float64 fp[11], float64 lut_f[32*32], int64 bid[n], ask[n]
  as_fixed.bin   int64 ip[6],    int64 lut_i[32*32],   int64 bid[n], ask[n]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(__file__))
import bench_models as bm  # noqa: E402
from hftmodel import strategy  # noqa: E402


@njit(cache=False)
def _outputs(kernel, bb, ba, bq, aq, inv, fp, ip, lut_f, lut_i):
    n = bb.shape[0]
    ob = np.empty(n, np.int64)
    oa = np.empty(n, np.int64)
    for i in range(n):
        ob[i], oa[i] = kernel(0, bb[i], ba[i], bq[i], aq[i], inv[i], 1.0, fp, ip, lut_f, lut_i)
    return ob, oa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/lobster")
    ap.add_argument("--ticker", default="INTC")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--out", default="output/kernel_vectors")
    a = ap.parse_args()

    ns = argparse.Namespace(synthetic=False, data=a.data, ticker=a.ticker)
    day = bm.load(ns)
    wc, wv, wt = bm.windows(day, False)
    c = bm.calibrate(day.slice_time(*wc))
    test = day.slice_time(*wt)
    reg = bm.models(c, wt[1], 0.5, 0.5)
    states = bm.book_states(test, a.n)
    out = os.path.join(a.out, a.ticker)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "states.bin"), "wb") as f:
        np.int64(len(states[0])).tofile(f)
        for s in states:
            s.astype("<i8").tofile(f)

    def expected(spec):
        ip = np.zeros(1, np.int64) if spec["ip"] is None else spec["ip"]
        lut_f = np.full((2, 2), 0.5) if spec["lut_f"] is None else spec["lut_f"]
        lut_i = np.zeros((2, 2), np.int64) if spec["lut_i"] is None else spec["lut_i"]
        return _outputs(spec["kernel"], *states, spec["fp"], ip, lut_f, lut_i)

    for fname, key in (("penny.bin", "5 penny, first-in-queue only"), ("as_float.bin", "3 AS+CST+gate"),
                       ("as_fixed.bin", "4 AS+CST+gate fixed-point (FPGA)")):
        spec = reg[key]
        ob, oa = expected(spec)
        with open(os.path.join(out, fname), "wb") as f:
            if fname == "as_fixed.bin":
                spec["ip"].astype("<i8").tofile(f)
                spec["lut_i"].astype("<i8").ravel().tofile(f)
            else:
                spec["fp"].astype("<f8").tofile(f)
                if fname == "as_float.bin":
                    assert spec["lut_f"].shape == (strategy.NQ_FX + 1, strategy.NQ_FX + 1)
                    spec["lut_f"].astype("<f8").ravel().tofile(f)
            ob.astype("<i8").tofile(f)
            oa.astype("<i8").tofile(f)
        print(f"{fname}: {key}, {int((ob >= 0).sum())} bids / {int((oa >= 0).sum())} asks quoted")
    print(f"{len(states[0]):,} states -> {out}")


if __name__ == "__main__":
    main()
