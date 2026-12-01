// C++ quote kernels, checked bit-for-bit against the Python/numba kernels and timed per quote.
//
//   python bench/export_kernel_vectors.py --data data/lobster --ticker INTC     (writes the vectors)
//   ./build-linux/kernel_bench ../output/kernel_vectors/INTC [reps]
//
// Same book states as bench/bench_models.py, so the ns/quote numbers line up with its numba column.
// Kernels mirror hftmodel/strategy.py exactly:
//   penny     penny_quote                       (the queue-priority quote; the trader's logic)
//   as_float  as_cst_quote   (A-S + CST skew + imbalance gate, double precision)
//   as_fixed  as_cst_quote_fx (Q16 fixed point = the FPGA golden model)
// Build with -ffp-contract=off (see Makefile) so double results match numba exactly (no FMA fusion).
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>

namespace {

enum { F_GAMMA, F_K, F_SIGMA, F_TAU, F_T_END, F_ALPHA, F_UNIT, F_MAX_POS, F_ONLINE_SIGMA, F_MIN_HALF, F_GATE, N_F };
enum { I_C_INV, I_C_HALF, I_Q_RECIP, I_MAX_POS, I_NQ, I_FRAC, N_I };
constexpr int NQ = 31, LUT_N = 32, RECIP_SHIFT = 24;
constexpr int64_t QTY_MAX = (int64_t(1) << 24) - 1;

struct Quote { int64_t bid, ask; };

// ---------------------------------------------------------------- kernels
inline Quote penny(int64_t bb, int64_t ba, int64_t bq, int64_t aq, int64_t inv, const double* fp) {
    const int64_t spread = ba - bb;
    int64_t bid = bb, ask = ba;
    if (spread >= 3) { bid = bb + 1; ask = ba - 1; }
    else if (spread == 2) {
        const bool buy_side = inv < 0 || (inv == 0 && bq >= aq);
        if (buy_side) bid = bb + 1; else ask = ba - 1;
    }
    if (double(inv) >= fp[F_MAX_POS]) bid = -1;
    if (double(inv) <= -fp[F_MAX_POS]) ask = -1;
    return {bid, ask};
}

// Precomputed per-parameter-set constant: log1p(g/k)/g does not depend on the book (numba recomputes it
// every call; hoisting it is the first optimisation and changes no result bit).
struct AsConst { double g, sig2tau, half, alpha, unit, gate, max_pos; };

inline AsConst as_const(const double* fp) {
    const double g = fp[F_GAMMA], sig = fp[F_SIGMA], tau = fp[F_TAU];
    double half = 0.5 * g * sig * sig * tau + std::log1p(g / fp[F_K]) / g;
    half = std::max(half, fp[F_MIN_HALF]);
    return {g, 0.0, half, fp[F_ALPHA], fp[F_UNIT], fp[F_GATE], fp[F_MAX_POS]};
}

// Straight port of as_cst_quote (constant sigma, constant tau > 0).
inline Quote as_float(int64_t bb, int64_t ba, int64_t bq, int64_t aq, int64_t inv, const double* fp,
                      const double* lut, const AsConst& k) {
    const double g = fp[F_GAMMA], sig = fp[F_SIGMA], tau = fp[F_TAU];
    const double s = 0.5 * double(bb + ba);
    double r = s - double(inv) * g * sig * sig * tau;
    bool bid_ok = true, ask_ok = true;
    if (ba - bb == 1 && (k.alpha != 0.0 || k.gate < 1.0)) {
        const int64_t x = std::min<int64_t>(std::max<int64_t>(int64_t(double(bq) / k.unit + 0.5), 1), NQ);
        const int64_t y = std::min<int64_t>(std::max<int64_t>(int64_t(double(aq) / k.unit + 0.5), 1), NQ);
        const double pu = lut[x * LUT_N + y];
        r += k.alpha * (2.0 * pu - 1.0);
        bid_ok = 1.0 - pu <= k.gate;
        ask_ok = pu <= k.gate;
    }
    int64_t bid = int64_t(std::floor(r - k.half));
    int64_t ask = int64_t(std::ceil(r + k.half));
    bid = std::min(bid, ba - 1);
    ask = std::max(ask, bb + 1);
    if (!bid_ok) bid = -1;
    if (!ask_ok) ask = -1;
    if (double(inv) >= k.max_pos) bid = -1;
    if (double(inv) <= -k.max_pos) ask = -1;
    return {bid, ask};
}

inline Quote as_fixed(int64_t bb, int64_t ba, int64_t bq, int64_t aq, int64_t inv, const int64_t* ip, const int64_t* lut) {
    const int64_t frac = ip[I_FRAC];
    int64_t r = (bb + ba) << (frac - 1);
    r -= inv * ip[I_C_INV];
    int64_t gate = 3;
    if (ba - bb == 1) {
        const int64_t n = ip[I_NQ], half = int64_t(1) << (RECIP_SHIFT - 1);
        const int64_t x = std::min(std::max((std::min(bq, QTY_MAX) * ip[I_Q_RECIP] + half) >> RECIP_SHIFT, int64_t(1)), n);
        const int64_t y = std::min(std::max((std::min(aq, QTY_MAX) * ip[I_Q_RECIP] + half) >> RECIP_SHIFT, int64_t(1)), n);
        const int64_t e = lut[x * LUT_N + y];
        r += e >> 2;
        gate = e & 3;
    }
    int64_t bid = (r - ip[I_C_HALF]) >> frac;
    int64_t ask = -((-(r + ip[I_C_HALF])) >> frac);
    bid = std::min(bid, ba - 1);
    ask = std::max(ask, bb + 1);
    if ((gate & 1) == 0) bid = -1;
    if ((gate & 2) == 0) ask = -1;
    if (inv >= ip[I_MAX_POS]) bid = -1;
    if (inv <= -ip[I_MAX_POS]) ask = -1;
    return {bid, ask};
}

// ---------------------------------------------------------------- io
template <class T>
bool read_n(FILE* f, std::vector<T>& v, size_t n) { v.resize(n); return std::fread(v.data(), sizeof(T), n, f) == n; }

FILE* open(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s (run bench/export_kernel_vectors.py)\n", p.c_str()); std::exit(1); }
    return f;
}

struct States { size_t n = 0; std::vector<int64_t> bb, ba, bq, aq, inv; };

States load_states(const std::string& dir) {
    FILE* f = open(dir + "/states.bin");
    States s;
    int64_t n = 0;
    if (std::fread(&n, 8, 1, f) != 1) std::exit(1);
    s.n = size_t(n);
    if (!read_n(f, s.bb, s.n) || !read_n(f, s.ba, s.n) || !read_n(f, s.bq, s.n) || !read_n(f, s.aq, s.n) ||
        !read_n(f, s.inv, s.n)) { std::fprintf(stderr, "short states.bin\n"); std::exit(1); }
    std::fclose(f);
    return s;
}

inline void keep(int64_t v) { asm volatile("" : : "r"(v) : "memory"); }

// Times one pass over all states (best and median of reps), after checking every output.
template <class K>
void run(const char* name, const States& s, const std::vector<int64_t>& eb, const std::vector<int64_t>& ea, int reps, K k) {
    size_t bad = 0, first_bad = 0;
    for (size_t i = 0; i < s.n; ++i) {
        const Quote q = k(i);
        if (q.bid != eb[i] || q.ask != ea[i]) { if (!bad) first_bad = i; ++bad; }
    }
    std::vector<double> ns;
    for (int r = 0; r < reps; ++r) {
        int64_t acc = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < s.n; ++i) { const Quote q = k(i); acc += q.bid ^ q.ask; }
        const auto t1 = std::chrono::steady_clock::now();
        keep(acc);
        ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / double(s.n));
    }
    std::sort(ns.begin(), ns.end());
    std::printf("%-9s  %8.2f ns/quote median  %8.2f min   mismatches vs numba: %zu / %zu", name, ns[ns.size() / 2], ns[0], bad, s.n);
    if (bad) std::printf("  (first at state %zu: got %lld/%lld want %lld/%lld)", first_bad,
                         (long long)k(first_bad).bid, (long long)k(first_bad).ask, (long long)eb[first_bad], (long long)ea[first_bad]);
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: kernel_bench <vector dir> [reps]\n"); return 2; }
    const std::string dir = argv[1];
    const int reps = argc > 2 ? std::atoi(argv[2]) : 21;
    const States s = load_states(dir);
    std::printf("%zu book states from %s, %d timed passes each\n", s.n, dir.c_str(), reps);
    int rc = 0;
    {
        FILE* f = open(dir + "/penny.bin");
        std::vector<double> fp; std::vector<int64_t> eb, ea;
        if (!read_n(f, fp, N_F) || !read_n(f, eb, s.n) || !read_n(f, ea, s.n)) return 1;
        std::fclose(f);
        const double* p = fp.data();
        run("penny", s, eb, ea, reps, [&](size_t i) { return penny(s.bb[i], s.ba[i], s.bq[i], s.aq[i], s.inv[i], p); });
    }
    {
        FILE* f = open(dir + "/as_float.bin");
        std::vector<double> fp, lut; std::vector<int64_t> eb, ea;
        if (!read_n(f, fp, N_F) || !read_n(f, lut, LUT_N * LUT_N) || !read_n(f, eb, s.n) || !read_n(f, ea, s.n)) return 1;
        std::fclose(f);
        const AsConst k = as_const(fp.data());
        const double* p = fp.data(); const double* l = lut.data();
        run("as_float", s, eb, ea, reps, [&](size_t i) { return as_float(s.bb[i], s.ba[i], s.bq[i], s.aq[i], s.inv[i], p, l, k); });
    }
    {
        FILE* f = open(dir + "/as_fixed.bin");
        std::vector<int64_t> ip, lut, eb, ea;
        if (!read_n(f, ip, N_I) || !read_n(f, lut, LUT_N * LUT_N) || !read_n(f, eb, s.n) || !read_n(f, ea, s.n)) return 1;
        std::fclose(f);
        const int64_t* p = ip.data(); const int64_t* l = lut.data();
        run("as_fixed", s, eb, ea, reps, [&](size_t i) { return as_fixed(s.bb[i], s.ba[i], s.bq[i], s.aq[i], s.inv[i], p, l); });
    }
    return rc;
}
