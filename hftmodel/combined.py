"""Combined model: queue-priority penny quoting + order-flow defence + SPY defence.

This is the single candidate meant to run identically on the CPU contestant and the FPGA.

Per book update, three independent pieces:

1. Quote: ``strategy.penny_quote`` (improve the spread by one tick where that makes us first;
   never join the back of a queue -> backtest with ``join_queue=False``).
2. Order-flow defence: if net same-side market orders over the trailing ``flow_window_ms``
   reach ``flow_net``, pull the quote that run is about to hit (buys -> pull the ask).
3. SPY defence: if SPY's mid moved >= ``spy_k`` ticks within ``spy_window_ms``, pull the
   threatened quote (SPY up -> pull the ask) for ``spy_hold_ms``.

The two defences give pull bits; their OR is applied to the penny quote. Hardware view:

    pull_bid = (flow_net_count <= -flow_net) | (spy_dir < 0 & spy_age < hold)
    pull_ask = (flow_net_count >=  flow_net) | (spy_dir > 0 & spy_age < hold)
    bid      = pull_bid ? NONE : penny_bid      ask = pull_ask ? NONE : penny_ask

flow_net_count is an up/down counter over a time window of market-order prints (a small
ring buffer of timestamps), the SPY trigger is a subtract-and-compare against SPY's mid
``spy_window_ms`` ago. Both are a few registers next to the penny datapath.

In the backtester the defences enter as the per-row ``ext`` signal: -1 pulls the bid,
+1 the ask, 2 both.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import calibration, signals

MS = 1_000_000


@dataclass
class PennyDefendParams:
    flow_window_ms: float | None = 200.0   # None disables the order-flow defence
    flow_net: int = 2
    spy_window_ms: float | None = 20.0     # None disables the SPY defence
    spy_k: float = 1.0
    spy_hold_ms: float = 100.0

    def as_dict(self):
        return asdict(self)


def flow_signal(day, window_ms: float, m: int) -> np.ndarray:
    """+1 (pull the ask) when net buy market orders over the trailing window >= m, -1 for sells.

    Same rule as scripts/edges.py. Signal-only rows (type 0) carry no market orders.
    """
    first, _, side, _ = calibration.market_orders(day)
    t, s = day.ts[first], side
    cb, cs = np.r_[0, np.cumsum(s > 0)], np.r_[0, np.cumsum(s < 0)]
    hi = np.searchsorted(t, day.ts, side="right")
    lo = np.searchsorted(t, day.ts - int(window_ms * MS), side="right")
    net = (cb[hi] - cb[lo]) - (cs[hi] - cs[lo])
    return np.where(net >= m, 1, np.where(net <= -m, -1, 0)).astype(np.int8)


def merge_ext(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """OR of two pull signals in the -1/0/+1/2 encoding (2 = pull both)."""
    pull_bid = (a == -1) | (a == 2) | (b == -1) | (b == 2)
    pull_ask = (a == 1) | (a == 2) | (b == 1) | (b == 2)
    return np.where(pull_bid & pull_ask, 2, np.where(pull_bid, -1, np.where(pull_ask, 1, 0))).astype(np.int8)


def build(day, p: PennyDefendParams, spy=None):
    """Returns (day to replay, ext). With the SPY defence on, the day gains signal-only rows."""
    if p.spy_window_ms is not None:
        if spy is None:
            raise ValueError("SPY defence needs the SPY day")
        tt, dd = signals.spy_triggers(spy, p.spy_window_ms, p.spy_k)
        day, ext = signals.with_signal(day, tt, dd, p.spy_hold_ms)
    else:
        ext = np.zeros(len(day), np.int8)
    if p.flow_window_ms is not None:
        ext = merge_ext(ext, flow_signal(day, p.flow_window_ms, p.flow_net))
    return day, ext


FLOW_GRID = [(W, m) for W in (50, 200, 1000, 5000) for m in (1, 2, 3, 5)]
SPY_GRID = [(W, k, H) for W in (1, 5, 20) for k in (1, 2, 3) for H in (5, 20, 100)]
