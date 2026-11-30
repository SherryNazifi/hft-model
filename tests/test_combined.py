import numpy as np

from hftmodel import backtest as bt
from hftmodel import combined, strategy, synthetic


def test_merge_ext_is_or_of_pull_bits():
    a = np.array([0, -1, 1, 0, -1, 2, 1], np.int8)
    b = np.array([0, 0, 0, 1, 1, 0, 1], np.int8)
    assert combined.merge_ext(a, b).tolist() == [0, -1, 1, 1, 2, 2, 1]
    assert combined.merge_ext(a, np.zeros_like(a)).tolist() == a.tolist()


def _day():
    return synthetic.simulate(60_000, seed=3)


def _run(day, ext):
    p = strategy.ASParams(max_pos=5)
    cfg = bt.BacktestConfig(join_queue=False)
    return bt.run(day, strategy.penny_quote, p.fp(), lut_f=np.full((2, 2), 0.5), cfg=cfg, ext=ext)


def test_ext_two_pulls_both_sides():
    day = _day()
    res = _run(day, np.full(len(day), 2, np.int8))
    assert len(res.fills["t"]) == 0 and res.n_orders == 0


def test_ext_minus_one_pulls_only_the_bid():
    day = _day()
    only_bid_pulled = _run(day, np.full(len(day), -1, np.int8))
    assert (only_bid_pulled.fills["side"] == 1).sum() == 0          # never buys
    assert (only_bid_pulled.fills["side"] == -1).sum() > 0          # still sells


def test_build_flow_only_matches_flow_signal():
    day = _day()
    p = combined.PennyDefendParams(flow_window_ms=200, flow_net=2, spy_window_ms=None)
    d, ext = combined.build(day, p)
    assert d is day
    assert np.array_equal(ext, combined.flow_signal(day, 200, 2))


def test_build_without_defences_is_plain_penny():
    day = _day()
    p = combined.PennyDefendParams(flow_window_ms=None, spy_window_ms=None)
    d, ext = combined.build(day, p)
    assert not ext.any()
    a, b = _run(d, ext), _run(day, None)
    assert a.pnl_liquidated == b.pnl_liquidated and len(a.fills["t"]) == len(b.fills["t"])
