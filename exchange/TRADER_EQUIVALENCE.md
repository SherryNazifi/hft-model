# Live trader vs penny kernel

Does the CPU trader (`src/trader.cpp`) quote exactly like the penny kernel the backtest uses
(`hftmodel/strategy.py:penny_quote`)?

## What the test checks

The trader's quote decision lives in `include/penny_quote.hpp` (`penny::penny_desired`), and
`Trader::on_tob` calls it. It was moved out of `on_tob` unchanged. `tests/test_trader_quote.cpp` does the
following:

* It reads the book states exported by `bench/export_kernel_vectors.py`. These are the INTC test window,
  13:15–15:55, with inventories of −6 to +6 lots. It also reads the kernel's expected bid/ask for each state.
* It converts lots to shares with the trader's default `--qty` (100). It checks that the kernel's limit
  (5 lots) × 100 equals the trader's default `--max-pos` (500).
* It requires the trader's bid and ask to equal the kernel's on every state. "No quote" is `0` for the
  trader and `-1` for the kernel.

It covers only the quote decision: the desired prices and the inventory limit. Order management (`plan()`),
the flow defence and the network path are not tested. See the differences below.

## How to run it

```bash
cd exchange
make test-quote                                  # exports INTC vectors first if they are missing
make test-quote QUOTE_VEC=../output/kernel_vectors/MSFT    # after exporting MSFT
make test-quote QUOTE_VEC=../output/kernel_vectors/AAPL    # covers spreads of 3+ ticks
```

The test needs the Python environment and the LOBSTER data, so it is separate from `make test`, which also
runs in the Docker Linux build.

## Result

| | states | spread 1 / 2 / ≥3 | at the inventory limit | mismatches |
|---|---|---|---|---|
| INTC | 230,418 | 184,327 / 46,091 / 0 | 70,983 | **0** |
| MSFT | 260,436 | 203,142 / 57,294 / 0 | 80,237 | **0** |
| AAPL | 171,018 | 1,142 / 2,347 / 167,529 | 52,510 | **0** |

The trader's quote decision equals the penny kernel on every state.

**Spreads of 3+ ticks:** INTC and MSFT never have one in the test window. AAPL, a wide-spread name, covers
that branch with 167,529 states and 0 mismatches. So every branch of the decision is tested: spread 1,
spread 2 and spread 3+, each with the inventory limit on both sides.

## Known differences between the live trader and the backtest

None of these are fixed. Each line says how the difference could change results and which side it favors,
meaning which one is likely to look better.

1. **Partial fills and lot rounding.** The backtest gives the kernel `round(position / qty)` (banker's
   rounding). The trader uses exact shares.
   - At +450 shares the trader stops bidding; the backtest rounds to 4 lots and keeps bidding.
   - At +40 shares with a 2-tick spread, the trader improves the ask because it is long. The backtest
     rounds to 0 and picks the side by queue imbalance.

   *Effect:* the backtest trades a little more near the limit and after partial fills. It favors neither
   side systematically; it adds noise.
2. **`keep-ticks` 1 vs 0.** The trader keeps a resting order up to 1 tick behind a better price someone else
   just posted, even when it could move to an empty price and be first. The backtest uses
   `keep_behind_ticks=0`.

   *Effect:* the trader sits behind more often instead of being first, and fills that come when the level
   ahead clears are adverse. The README found that keeping orders behind made results worse. **Favors the
   backtest.**
3. **Different keep rules.**
   - The backtest (`join_queue=False`) keeps any less aggressive resting order, however far behind, whenever
     the desired price already has a queue. When the desired price is empty, it always moves there.
   - The trader keeps an order only at the desired price, at the best price, or within `keep-ticks`.
     Otherwise it cancels, and it only posts where it would improve the best price.

   *Effect:* the backtest can hold stale orders several ticks behind that fill only on large moves. The
   trader cancels them. When the spread widens, the backtest moves to the new empty price while the trader
   keeps its place at the old best price. **Mixed;** the stale-order case likely favors the trader.
4. **Decision trigger and own orders in the book.**
   - The trader decides only on the newest market update in each received batch, so it skips intermediate
     states during bursts.
   - Its book includes its own orders and other contestants' orders. Its own size counts in the
     queue-imbalance tie-break at a 2-tick spread, and rivals compete for the same "first in line" slot.
   - The backtest decides on every LOBSTER message, against a book with no own orders and no rivals.

   *Effect:* the trader reacts to fewer states and has to win against other contestants. **Favors the
   backtest.**
5. **Flow defence timing.** Both are off by default.
   - The trader learns of a trade only when its print arrives over the network. It counts prints over the
     window in exchange time × `--speed`, and its ring buffer drops the oldest prints past 4,096.
   - The backtest's signal (`combined.py`) is computed at the exact replay time, then delayed by the
     configured latency.

   *Effect:* the trader pulls quotes later, and at speeds other than 1 its window can differ from the one
   that was tuned. **Favors the backtest.**
