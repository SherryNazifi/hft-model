// The penny ("first in line") quote decision used by the CPU trader (src/trader.cpp).
// Same rule as hftmodel/strategy.py:penny_quote; tests/test_trader_quote.cpp checks they agree
// on exported book states.
#pragma once
#include <cstdint>

namespace penny {

constexpr uint32_t kDefaultQty = 100;      // trader --qty default (shares)
constexpr int64_t kDefaultMaxPos = 500;    // trader --max-pos default (shares)

struct Desired { uint32_t bid, ask; };     // ticks; 0 = no quote on that side

// bid < ask, both valid. position in shares.
//   spread >= 3 ticks: improve both sides by one tick (we are first at the new price)
//   spread == 2      : improve one side only: the one that reduces inventory, else the side the
//                      queue imbalance favours
//   spread == 1      : stay at the touch
// A side is dropped if one more fill there would take |position| beyond max_pos.
inline Desired penny_desired(uint32_t bid, uint32_t ask, uint32_t bid_qty, uint32_t ask_qty,
                             int64_t position, uint32_t qty, int64_t max_pos) {
    const uint32_t spread = ask - bid;
    uint32_t db = bid, da = ask;
    if (spread >= 3) { db = bid + 1; da = ask - 1; }
    else if (spread == 2) {
        const bool buy_side = position < 0 || (position == 0 && bid_qty >= ask_qty);
        if (buy_side) db = bid + 1; else da = ask - 1;
    }
    if (position + int64_t(qty) > max_pos) db = 0;
    if (position - int64_t(qty) < -max_pos) da = 0;
    return {db, da};
}

}  // namespace penny
