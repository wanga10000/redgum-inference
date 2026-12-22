#pragma once
// Speculative sampling for temperature > 0.
// The target distribution matches sample_logits() in worker.cpp: softmax(logit/temp) over the full
// vocabulary, optionally truncated to the smallest top-p nucleus in descending order
// (ties by token id). DSpark proposes deterministic tokens, so a draft token d is kept with
// probability P(d); on rejection the next token is drawn from P with d removed. The emitted
// sequence then has exactly the distribution of plain sampling.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
namespace flash::spec {
class Target {
public:
    static constexpr int n = 129280, half = 64640;
    Target(const float* left, const float* right, int best, float temp, float top_p, bool fast = false) {
        static thread_local std::vector<double> p_buf;
        static thread_local std::vector<int> id_buf;
        static thread_local std::vector<char> in_buf;
        p_buf.resize(n); id_buf.resize(n); in_buf.resize(n);
        p = p_buf.data(); ids = id_buf.data(); member = in_buf.data();
        auto value = [&](int i) { return i < half ? left[i] : right[i - half]; };
        double high = value(best);
        if (fast && nucleus(left, right, value(best), temp, top_p)) {
            all = false;
            std::memset(member, 0, n);
            for (int i = 0; i < end; i++) member[ids[i]] = 1;
            return;
        }
        z = 0;
        for (int i = 0; i < n; i++) z += (p[i] = std::exp((value(i) - high) / temp));
        std::iota(ids, ids + n, 0);
        end = n;
        all = top_p >= 1;
        if (!all) {
            auto cmp = [&](int a, int b) { return p[a] == p[b] ? a < b : p[a] > p[b]; };
            end = 0;
            double sum = 0;
            for (int k = 256; k < 2 * n && sum < top_p * z; k *= 2) {
                int upto = std::min(k, n);
                std::partial_sort(ids + end, ids + upto, ids + n, cmp);
                while (end < upto && sum < top_p * z) sum += p[ids[end++]];
                if (upto == n) break;
            }
            z = sum;
            std::memset(member, 0, n);
            for (int i = 0; i < end; i++) member[ids[i]] = 1;
        }
    }
    double prob(int t) const { return (all || member[t]) ? p[t] / z : 0.0; }
    // Plain draw from P (same walk as sample_logits() in worker.cpp).
    int draw(std::mt19937_64& rng) const { return walk(rng, -1, z); }
    // Draw from P with token t removed and renormalized (residual after rejecting a deterministic draft).
    int draw_without(int t, std::mt19937_64& rng) const {
        if (!(all || member[t])) return draw(rng);
        double rest = z - p[t];
        if (!(rest > 0)) return draw(rng);
        return walk(rng, t, rest);
    }
private:
    // Smallest top-p nucleus without a double exp() for every token.
    // An eight-lane float exp bounds the total mass. Only plausible
    // candidates get the original double exp, order and summation. When the
    // bounds cannot decide where the nucleus ends, the caller runs the
    // original full scan. No random number is drawn here.
    static __m256 approximate_exp(__m256 x) {
        const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), x);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), r);
        __m256 y = _mm256_set1_ps(1.9875691500e-4f);
        for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, .5f, 1.f, 1.f})
            y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
        const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
        return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
    }
    bool nucleus(const float* left, const float* right, float high, float temp, float top_p) {
        if (!(top_p > 0 && top_p < 1 && temp > 0 && std::isfinite(high))) return false;
        static_assert(half % 8 == 0);
        const __m256 top = _mm256_set1_ps(high), scale = _mm256_set1_ps(1 / temp);
        for (float cut : {8.f, 14.f}) {
            const __m256 edge = _mm256_set1_ps(-cut), low = _mm256_set1_ps(-80.f);
            __m256d tail0 = _mm256_setzero_pd(), tail1 = tail0;
            int count = 0;
            double mass = 0;
            for (int side = 0; side < 2; side++) {
                const float* x = side ? right : left;
                for (int i = 0; i < half; i += 8) {
                    const __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), top), scale);
                    const __m256 keep = _mm256_cmp_ps(d, edge, _CMP_NLE_UQ);  // NaN counts as a candidate
                    const __m256 e = _mm256_andnot_ps(keep, approximate_exp(_mm256_max_ps(d, low)));
                    tail0 = _mm256_add_pd(tail0, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
                    tail1 = _mm256_add_pd(tail1, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
                    for (unsigned m = _mm256_movemask_ps(keep); m; m &= m - 1) {
                        const int j = i + __builtin_ctz(m), id = side * half + j;
                        ids[count++] = id;
                        mass += (p[id] = std::exp((x[j] - double(high)) / temp));
                    }
                }
            }
            alignas(32) double lanes[4];
            _mm256_store_pd(lanes, _mm256_add_pd(tail0, tail1));
            const double tail = lanes[0] + lanes[1] + lanes[2] + lanes[3];
            if (!std::isfinite(mass) || !std::isfinite(tail)) return false;
            // The float path is within 1e-4 of each tail term, including the
            // rounding of its argument. Double accumulation is far below 1e-9.
            const double lower = top_p * (mass + tail * (1 - 1e-4)) * (1 - 1e-9);
            const double upper = top_p * (mass + tail * (1 + 1e-4)) * (1 + 1e-9);
            if (mass * (1 - 1e-9) < upper) continue;  // the nucleus may reach past the cut
            auto cmp = [&](int a, int b) { return p[a] == p[b] ? a < b : p[a] > p[b]; };
            double sum = 0;
            int j = 0;
            for (int k = 256; j < count && sum < lower; k *= 2) {
                const int upto = std::min(k, count);
                std::partial_sort(ids + j, ids + upto, ids + count, cmp);
                while (j < upto && sum < lower) sum += p[ids[j++]];
            }
            if (sum < upper) return false;  // the exact total decides this one
            // The cut compared floats. Near it the exact order could differ.
            if (!j || p[ids[j - 1]] <= std::exp(-double(cut)) * (1 + 1e-4)) continue;
            end = j; z = sum;
            return true;
        }
        return false;
    }
    double* p; int* ids; char* member; double z; int end; bool all;
    int walk(std::mt19937_64& rng, int skip, double total) const {
        double u = std::generate_canonical<double, 53>(rng) * total;
        int last = -1;
        for (int i = 0; i < end; i++) {
            int id = ids[i];
            if (id == skip) continue;
            last = id;
            if ((u -= p[id]) < 0) return id;
        }
        return last;
    }
};
}
