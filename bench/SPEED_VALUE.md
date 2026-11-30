# Value of speed for the penny model

How much is lower latency worth to the penny (queue priority) model, and how much does
that depend on the backtest's queue assumption?

## Run

```bash
.venv/bin/python bench/speed_value.py --data data/lobster
```

The script uses the penny first-in-queue-only model (the CPU trader's model) with no overlays. It calibrates on
09:35–10:35 and reports out of sample on 13:15–15:55, for INTC and MSFT on 2012-06-21. Quotes are 100 shares.
It sweeps round-trip latencies of 1, 5, 10, 50, 100, 500, 1000, 2000 and 5000 µs, with maker fees of 0 and
−$0.002/share (rebate).
It writes `output/speed_value/results.csv` (PnL, fills, first-in-queue %, 1 s markout and value of speed per
point) and `breakeven.csv`.

Queue models (`BacktestConfig.queue_model`) set the share of cancels at our price that come from ahead of us:

* **power** (default): a³/(a³+b³), where a is the size ahead of us and b the size behind.
* **first**: all of them (optimistic).
* **last**: none, so only executions move us up (pessimistic).

**Value of speed** = PnL at 1 µs − PnL at the given latency.

## Value of speed ($)

Each cell gives first / power / last.

| | 100 µs | 500 µs | 1 ms | 2 ms | 5 ms |
|---|---|---|---|---|---|
| INTC, no fee | −12 / −6 / −6 | −5 / 7 / 16 | 2 / 19 / 12 | −12 / 30 / 47 | 3 / 50 / 56 |
| INTC, rebate | −4 / 3 / 3 | 20 / 35 / 45 | 32 / 52 / 47 | 25 / 70 / 89 | 43 / 94 / 101 |
| MSFT, no fee | −15 / −1 / −3 | −2 / 7 / 11 | 6 / 38 / 21 | 32 / 64 / 66 | 46 / 81 / 91 |
| MSFT, rebate | −1 / 13 / 13 | 41 / 52 / 59 | 54 / 91 / 77 | 88 / 124 / 130 | 107 / 146 / 158 |

PnL at 1 µs is −$5 to −$7 (INTC) and −$32 (MSFT) with no fee, and +$69 to +$71 (INTC) and +$83 (MSFT) with the rebate.

## Break-even latency (rebate)

The break-even is where PnL crosses zero, interpolated in log latency.

| | first | power | last |
|---|---|---|---|
| INTC | still positive at 5 ms | 1.87 ms | 1.42 ms |
| MSFT | 1.78 ms | 0.86 ms | 1.07 ms |

With no fee, PnL is negative at every latency for every queue model, so there is no break-even.

## Findings

* **Up to 100 µs the queue model barely matters.** The three models differ by at most about $15. Over 90% of
  fills come with nothing ahead of us, so the cancel rule rarely applies.
* **From 500 µs on it matters a lot.** "first" lowers the value of speed by roughly half on INTC and about 30%
  on MSFT, and pushes break-even out by about 1 ms. Its 1 s markout stays near zero at slow latencies. Under
  "power" and "last" the markout falls to about −0.3 tick at 5 ms.
* **"power" is close to the pessimistic bound.** Its value of speed is within about 10–20% of "last", so the
  default assumption is closer to conservative than optimistic.
* **The strategy needs the rebate.** It loses at every latency without it. With the rebate, it breaks even at
  roughly 1–2 ms.

## Caveats

* **One day of data.** There are a few hundred fills per run, and the PnL curves are not smooth: on INTC,
  100 µs beats 50 µs.
* **Noise.** Differences under about $15 are noise, which is why some short-latency values are negative. The
  break-even ranking between "power" and "last" on MSFT comes from one noisy point, so read break-evens as
  roughly 1–2 ms.
* **Cancel rule only.** The queue models only change how cancels move us up the queue. Every model starts our
  order at the back of the visible queue when it arrives, so what speed buys at the front of the queue is the
  same in all three.
* **The rebate is an assumption.** Real rebates depend on the fee tier.
