// The live trader's quote decision (include/penny_quote.hpp, called by src/trader.cpp) must equal the
// penny kernel (hftmodel/strategy.py:penny_quote) on every exported book state.
//
//   python bench/export_kernel_vectors.py --data data/lobster --ticker INTC
//   ./build/test_trader_quote ../output/kernel_vectors/INTC          (or: make test-quote)
//
// Vector files are written by bench/export_kernel_vectors.py:
//   states.bin  int64 n, then int64 bb[n], ba[n], bq[n], aq[n], inv[n]   (ticks, shares, lots)
//   penny.bin   float64 fp[11], int64 bid[n], ask[n]                     (-1 = no quote)
// The kernel works in lots, the trader in shares: position = inv * qty with the trader's default
// qty, and the kernel's lot limit times qty must equal the trader's default max-pos.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "penny_quote.hpp"

namespace {

constexpr int N_F = 11, F_MAX_POS = 7;   // hftmodel/strategy.py fp layout

template <class T>
bool read_n(FILE* f, std::vector<T>& v, size_t n) { v.resize(n); return std::fread(v.data(), sizeof(T), n, f) == n; }

FILE* open(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s (run bench/export_kernel_vectors.py)\n", p.c_str()); std::exit(1); }
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_trader_quote <vector dir>\n"); return 2; }
    const std::string dir = argv[1];

    FILE* f = open(dir + "/states.bin");
    int64_t n64 = 0;
    if (std::fread(&n64, 8, 1, f) != 1) { std::fprintf(stderr, "empty states.bin\n"); return 1; }
    const size_t n = size_t(n64);
    std::vector<int64_t> bb, ba, bq, aq, inv;
    if (!read_n(f, bb, n) || !read_n(f, ba, n) || !read_n(f, bq, n) || !read_n(f, aq, n) || !read_n(f, inv, n)) {
        std::fprintf(stderr, "short states.bin\n"); return 1;
    }
    std::fclose(f);

    f = open(dir + "/penny.bin");
    std::vector<double> fp;
    std::vector<int64_t> eb, ea;
    if (!read_n(f, fp, N_F) || !read_n(f, eb, n) || !read_n(f, ea, n)) { std::fprintf(stderr, "short penny.bin\n"); return 1; }
    std::fclose(f);

    const uint32_t qty = penny::kDefaultQty;
    const int64_t max_pos = penny::kDefaultMaxPos;
    if (fp[F_MAX_POS] * double(qty) != double(max_pos)) {
        std::fprintf(stderr, "FAIL: kernel max_pos %g lots x qty %u != trader max-pos %lld shares\n", fp[F_MAX_POS], qty,
                     (long long)max_pos);
        return 1;
    }

    size_t bad = 0, first_bad = 0, bids = 0, asks = 0, limited = 0;
    size_t by_spread[4] = {};   // spread 1, 2, >=3, other
    for (size_t i = 0; i < n; ++i) {
        const penny::Desired d = penny::penny_desired(uint32_t(bb[i]), uint32_t(ba[i]), uint32_t(bq[i]), uint32_t(aq[i]),
                                                      inv[i] * int64_t(qty), qty, max_pos);
        const int64_t b = d.bid ? int64_t(d.bid) : -1, a = d.ask ? int64_t(d.ask) : -1;
        if (b != eb[i] || a != ea[i]) { if (!bad) first_bad = i; ++bad; }
        bids += b >= 0; asks += a >= 0; limited += (b < 0 || a < 0);
        const int64_t s = ba[i] - bb[i];
        ++by_spread[s == 1 ? 0 : s == 2 ? 1 : s >= 3 ? 2 : 3];
    }
    std::printf("%zu states: spread 1/2/>=3 = %zu/%zu/%zu, %zu bids / %zu asks quoted, %zu with a side at the inventory limit\n",
                n, by_spread[0], by_spread[1], by_spread[2], bids, asks, limited);
    if (bad) {
        const size_t i = first_bad;
        const penny::Desired d = penny::penny_desired(uint32_t(bb[i]), uint32_t(ba[i]), uint32_t(bq[i]), uint32_t(aq[i]),
                                                      inv[i] * int64_t(qty), qty, max_pos);
        std::printf("FAIL: %zu / %zu mismatches; first at state %zu (bb %lld ba %lld bq %lld aq %lld inv %lld): "
                    "trader %u/%u kernel %lld/%lld\n", bad, n, i, (long long)bb[i], (long long)ba[i], (long long)bq[i],
                    (long long)aq[i], (long long)inv[i], d.bid, d.ask, (long long)eb[i], (long long)ea[i]);
        return 1;
    }
    std::printf("trader quote == penny kernel on all %zu states\n", n);
    return 0;
}
