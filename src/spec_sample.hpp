#pragma once
// Speculative sampling for temperature > 0.
// The target distribution matches sample_logits() in worker.cpp: softmax(logit/temp) over the full
// vocabulary, optionally truncated to the smallest top-p nucleus in descending order
// (ties by token id). DSpark proposes deterministic tokens, so a draft token d is kept with
// probability P(d); on rejection the next token is drawn from P with d removed. The emitted
// sequence then has exactly the distribution of plain sampling.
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
    Target(const float* left, const float* right, int best, float temp, float top_p) {
        static thread_local std::vector<double> p_buf;
        static thread_local std::vector<int> id_buf;
        static thread_local std::vector<char> in_buf;
        p_buf.resize(n); id_buf.resize(n); in_buf.resize(n);
        p = p_buf.data(); ids = id_buf.data(); member = in_buf.data();
        auto value = [&](int i) { return i < half ? left[i] : right[i - half]; };
        double high = value(best);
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
