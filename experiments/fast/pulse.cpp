// SPDX-License-Identifier: MIT
// One causal optical update. See experiments/pulse.py for the NumPy specification.
// The Python boundary supplies arrays of the exact calibrated dimensions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <new>
#include <utility>

namespace {
constexpr int X = 13, Z = 24, G = X * Z, N = 2 * G, L = 26, D = 16 * L, J = 51;
constexpr int Window = 12, Short = 4, K = J + N;
using Values = std::array<double, N>;
using Features = std::array<double, K>;

inline double sq(double a) { return a * a; }

double dot(const double *a, const double *b) {
    double lane[8] = {};
    for (int j = 0; j < D; j += 8)
        for (int k = 0; k < 8; ++k) lane[k] += a[j+k] * b[j+k];
    double total = 0;
    for (double x : lane) total += x;
    return total;
}

struct Point {
    double x, z;
    bool good;
};
struct Assets {
    const double *grid, *background, *scale, *basis;
    const double *templates;
    const double *pulses, *ratio, *left, *right, *space, *overlap, *gain;
};

struct Filter {
    const Assets a;
    const int mode, rank;
    const double threshold;
    std::array<Features, Window> history{};
    std::array<Point, 4> recent{};
    Values p;
    int cursor = 0, selected = -1, first = -1, seq = 48;
    double peak = 0, q = 0;

    Filter(Assets data, const double *initial, int method, double cut)
        : a(data), mode(method), rank(method == 1 ? 24 : 5), threshold(cut) {
        p.fill(1.0 / N);
        if (mode >= 2)
            for (int i = 0; i < Window; ++i)
                std::copy_n(initial + i*K, K, history[i].begin());
    }

    bool select() {
        if (mode < 2 || (first >= 0 && seq - first >= Short)) return false;
        const int size = mode == 2 ? J : K;
        Features diff{};
        for (int i = 0; i < Window; ++i) {
            const double w = i >= 8 ? 0.25 : (mode == 3 ? 0.0 : -0.125);
            const auto &h = history[(cursor+i) % Window];
            for (int k = 0; k < size; ++k) diff[k] += w * h[k];
        }
        const auto best = std::max_element(diff.begin(), diff.begin() + J);
        const double score = *best / std::sqrt(0.25 + (mode == 3 ? 1./24 : 0.125));
        if (score >= threshold && score > peak &&
            (mode == 2 || *best >= *std::max_element(diff.begin()+J, diff.end()))) {
            if (first < 0) first = seq;
            selected = static_cast<int>(best - diff.begin());
            peak = score;
        }
        return true;
    }

    void evidence(const int32_t *hist, Values &s) {
        // Freeze the subspace before reading any measurement from this exposure.
        const bool collect = select();
        double raw[D], y[D], z[D], clipped[D], initial[D], bw[D], left[24], right[5];
        int clipped_at[D], count = 0;
        for (int i = 0; i < 16; ++i) {
            double mean = 0;
            for (int b = 0; b < L; ++b) {
                const int k = i*L + b;
                raw[k] = hist[i*48 + b + 22] - a.background[k];
                mean += raw[k];
            }
            for (int k = i*L; k < (i+1)*L; ++k) {
                raw[k] -= mean / L;
                y[k] = raw[k];
                initial[k] = raw[k] / a.scale[k];
            }
        }
        for (int j = 0; j < rank; ++j) {
            const double *b = a.basis + D*j;
            left[j] = dot(b, raw);
            for (int k = 0; k < D; ++k) y[k] -= left[j] * b[k];
        }
        for (int k = 0; k < D; ++k) {
            z[k] = y[k] / a.scale[k];
            bw[k] = z[k] / a.scale[k];
            clipped[k] = std::clamp(z[k], -8., 8.);
            if (z[k] != clipped[k]) clipped_at[count++] = k;
        }
        for (int i = 0; i < N; ++i) s[i] = dot(a.templates + i*D, clipped);
        if (collect) {
            auto &f = history[cursor];
            for (int j = 0; j < J; ++j) f[j] = dot(a.pulses + j*D, initial);
            if (mode != 2) {
                for (int j = 0; j < 5; ++j) right[j] = dot(a.basis + j*D, bw);
                for (int i = 0; i < N; ++i) {
                    double e = s[i];
                    for (int n = 0; n < count; ++n) {
                        const int k = clipped_at[n];
                        e += (z[k] - clipped[k]) * a.templates[i*D+k];
                    }
                    f[J+i] = a.ratio[i] * e;
                    for (int k = 0; k < 5; ++k)
                        f[J+i] += a.left[i*5+k] * left[k] + a.right[i*5+k] * right[k];
                }
            }
            cursor = (cursor+1) % Window;
        }
        if (selected < 0) return;
        double reduction[4];
        for (int k = 0; k < 4; ++k)
            reduction[k] = dot(a.space + (4*selected+k)*D, clipped);
        for (int i = 0; i < N; ++i) {
            const int n = N * selected + i;
            for (int k = 0; k < 4; ++k) s[i] -= a.overlap[4*n+k] * reduction[k];
            s[i] *= a.gain[n];
        }
    }

    static void diffuse(const Values &in, Values &out, int stride, int width, double w) {
        for (int i = 0; i < N; ++i) {
            int j = (i/stride) % width;
            int lo = j ? i-stride : i, hi = j+1 < width ? i+stride : i;
            out[i] = (1-2*w)*in[i] + w*in[lo] + w*in[hi];
        }
    }

    void advance(const int32_t *hist, double *r) {
        Values s, a1, a2;
        evidence(hist, s);
        diffuse(p, a1, X, Z, .23);
        diffuse(a1, a2, 1, X, .12);
        const double old = .90*q, birth = .05*(1-q), weight = old+birth;
        double factor = 0;
        for (int i = 0; i < N; ++i) {
            const double switched = .998*a2[i] + .002*a2[(i+G)%N];
            const double prior = (old*(.83*switched + .17*p[i]) + birth/N)/weight;
            p[i] = prior * std::exp(std::clamp(3.5*s[i] - 6.125, -50., 50.));
            factor += p[i];
        }
        q = weight*factor / (1 - weight + weight*factor);
        for (double &x : p) x /= factor;
        const int best = static_cast<int>(std::max_element(p.begin(),p.end()) - p.begin());
        double marginal[G];
        for (int i = 0; i < G; ++i) marginal[i] = p[i] + p[i+G];
        const int m = static_cast<int>(std::max_element(marginal,marginal+G) - marginal);
        const double *xy = a.grid;
        double total = 0, x = 0, z = 0;
        for (int i = 0; i < G; ++i) {
            if (sq(xy[2*m]-xy[2*i]) + sq(xy[2*m+1]-xy[2*i+1]) > .12*.12) continue;
            x += marginal[i] * xy[2*i];
            z += marginal[i] * xy[2*i+1];
            total += marginal[i];
        }
        x /= total;
        z /= total;
        std::array<std::pair<double,double>, G> order;
        for (int i = 0; i < G; ++i)
            order[i] = {sq(xy[2*i]-x) + sq(xy[2*i+1]-z), marginal[i]};
        std::sort(order.begin(), order.end());
        double radius = 0, mass = 0;
        for (const auto &d : order) {
            radius = std::sqrt(d.first);
            mass += d.second;
            if (mass >= .90) break;
        }
        radius = std::max(.03, radius);
        const int j = best % G;
        const double offset2 = sq(x-xy[2*j]) + sq(z-xy[2*j+1]);
        bool good = q >= .5 && s[best] >= 2 && radius <= .18 && offset2 <= .12*.12;
        int matches = 0;
        for (const auto &u : recent)
            if (u.good && sq(x-u.x)+sq(z-u.z) <= .12*.12) ++matches;
        recent[seq%4] = {x,z,good};
        ++seq;
        r[0] = !good ? 0 : (matches >= 3 ? 2 : 1);
        r[1] = q;
        r[2] = s[best];
        r[3] = x;
        r[4] = z;
        r[5] = radius;
        r[6] = selected;
        r[7] = first;
        r[8] = peak;
    }
};
} // namespace

extern "C" {
Filter *pulse_init(const double *xy, const double *bg, const double *scale,
                   const double *basis, const double *templates, const double *pulses,
                   const double *ratio, const double *left, const double *right,
                   const double *space, const double *overlap, const double *gain,
                   const double *initial, int mode, double cut) {
    return new (std::nothrow) Filter({xy,bg,scale,basis,templates,pulses,ratio,left,
                                    right,space,overlap,gain},initial,mode,cut);
}
void pulse_update(Filter *p, const int32_t *hist, double *out) { p->advance(hist,out); }
void pulse_free(Filter *p) { delete p; }
}
