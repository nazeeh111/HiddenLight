// SPDX-License-Identifier: MIT
// One calibrated observation at a time. Two fixed deterministic grid readouts.
// This timing experiment rejects incomplete or disturbed exposures. See run.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>

namespace {
constexpr int H = 25, N = H * H, Z = 16, B = 48, Max = Z * B;

struct Point {
    double x, z;
    int slot;
};
using Grid = std::array<double, N>;

inline double square(double a) { return a * a; }

double median(std::array<double, Z> value) {
    std::sort(value.begin(), value.end());
    return (value[7] + value[8]) / 2;
}

// Independent lanes let the compiler vectorize without relaxed floating point.
float dot(const float *a, const float *b, int length) {
    float lane[16] = {};
    for (int j = 0; j < length; j += 16)
        for (int k = 0; k < 16; ++k)
            lane[k] += a[j + k] * b[j + k];
    float total = 0;
    for (float v : lane)
        total += v;
    return total;
}

struct Filter {
    const double *grid, *background, *noise, *wall, *ranges;
    const float *templates;
    const int gate, clip;
    const bool witness;
    const double support;
    Grid p;
    double q = 0;
    bool locked = false, published = false;
    int quiet = 0, weak = 0, used = 0, previous = -1, slot = 0;
    std::array<Point, 24> recent{};

    Filter(const double *xy, const double *bg, const double *sd, const double *bins,
           const double *mm, const float *bank, int g, int high, bool motion, double cut)
        : grid(xy), background(bg), noise(sd), wall(bins), ranges(mm), templates(bank), gate(g),
          clip(high), witness(motion), support(cut) {
        p.fill(1.0 / N);
    }

    bool usable(const int32_t *raw, const int32_t *mm) const {
        std::array<double, Z> wall_change, range_change;
        bool varies = false;
        for (int j = 0; j < Z; ++j) {
            int peak = 0;
            const int32_t *row = raw + j * B;
            for (int k = 0; k < B; ++k) {
                if (row[k] >= clip || row[k] < -clip)
                    return false;
                if (row[k] > row[peak])
                    peak = k;
                varies |= row[k] != row[0];
            }
            wall_change[j] = std::abs(peak - wall[j]);
            range_change[j] = std::abs(mm[j] - ranges[j]);
        }
        return varies && median(wall_change) <= 1.75 && median(range_change) <= 42;
    }

    void score(const int32_t *raw, double *centered, Grid &evidence) const {
        const int length = B - gate;
        double delay[B] = {};
        float input[Max];
        for (int j = 0; j < Z; ++j) {
            double mean = 0;
            for (int k = 0; k < length; ++k) {
                int i = j * B + gate + k;
                mean += (centered[j * length + k] = raw[i] - background[i]);
            }
            for (int k = 0; k < length; ++k)
                delay[k] += (centered[j * length + k] -= mean / length);
        }
        for (int j = 0; j < Z; ++j)
            for (int k = 0; k < length; ++k) {
                int i = j * length + k;
                const double x = (centered[i] - delay[k] / Z) / noise[j * B + gate + k];
                input[i] = static_cast<float>(std::clamp(x, -8., 8.));
            }
        for (int i = 0; i < N; ++i)
            evidence[i] = dot(templates + i * length * Z, input, length * Z);
    }

    // The supplied templates are already projected on the full array.
    double verify(const double *centered, int cell) const {
        const int length = B - gate;
        const float *t = templates + cell * length * Z;
        double a[Max];
        for (int j = 0; j < Z; ++j) {
            double mean = 0;
            for (int k = 0; k < length; ++k)
                mean += t[j * length + k];
            for (int k = 0; k < length; ++k)
                a[j * length + k] = t[j * length + k] - mean / length;
        }
        double least = std::numeric_limits<double>::infinity();
        for (int leave = 0; leave < 4; ++leave) {
            double ma[B] = {}, mb[B] = {};
            for (int j = 0; j < Z; ++j)
                if (j % 4 != leave)
                    for (int k = 0; k < length; ++k) {
                        ma[k] += a[j * length + k];
                        mb[k] += centered[j * length + k];
                    }
            double num = 0, den = 0;
            for (int j = 0; j < Z; ++j)
                if (j % 4 != leave)
                    for (int k = 0; k < length; ++k) {
                        const double v = a[j * length + k] - ma[k] / 12;
                        num += v * (centered[j * length + k] - mb[k] / 12);
                        den += square(v * noise[j * B + gate + k]);
                    }
            least = std::min(least, num / std::max(1e-9, std::sqrt(den)));
        }
        return least;
    }

    int step(const Grid &s) {
        const double live = .9 * q, birth = .05 * (1 - q), prior = live + birth;
        Grid vertical;
        for (int i = 0; i < N; ++i)
            vertical[i] = .5 * p[i] + .25 * p[i < H ? i : i - H] + .25 * p[i >= N - H ? i : i + H];
        double bf = 0;
        for (int i = 0; i < N; ++i) {
            const double mixed = .5 * vertical[i] + .25 * vertical[i % H == 0 ? i : i - 1] +
                                 .25 * vertical[i % H == H - 1 ? i : i + 1];
            const double prob = (live * (.84 * mixed + .16 * p[i]) + birth / N) / prior;
            p[i] = prob * std::exp(std::clamp(4 * s[i] - 8., -50., 50.));
            bf += p[i];
        }
        q = prior * bf / (1 - prior + prior * bf);
        for (double &pi : p)
            pi /= bf;
        return static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
    }

    double locate(int best, Point &pos, int &nearest) const {
        double mass = 0;
        for (int i = 0; i < N; ++i) {
            const double d =
                square(grid[2 * i] - grid[2 * best]) + square(grid[2 * i + 1] - grid[2 * best + 1]);
            if (d <= .12 * .12) {
                mass += p[i];
                pos.x += p[i] * grid[2 * i];
                pos.z += p[i] * grid[2 * i + 1];
            }
        }
        pos.x /= mass;
        pos.z /= mass;
        // Only positions with a 90% mass radius within 18 cm can be
        // reported. Sort just those neighbors. Outside cells cannot change
        // that quantile when this test succeeds.
        std::array<std::pair<double, int>, N> distances;
        double best_distance = std::numeric_limits<double>::infinity(), inside = 0;
        int count = 0;
        for (int i = 0; i < N; ++i) {
            double d = square(grid[2 * i] - pos.x) + square(grid[2 * i + 1] - pos.z);
            if (d > 0.18 * 0.18)
                continue;
            distances[count++] = {d, i};
            if (d < best_distance) {
                nearest = i;
                best_distance = d;
            }
            inside += p[i];
        }
        if (inside >= .9) {
            std::sort(distances.begin(), distances.begin() + count);
            mass = 0;
            for (int k = 0; k < count; ++k) {
                mass += p[distances[k].second];
                if (mass >= .9)
                    return std::max(.025, std::sqrt(distances[k].first));
            }
        }
        return std::numeric_limits<double>::infinity();
    }

    void observe(Point pos) {
        if (previous >= 0 && slot - previous > 12) {
            locked = false;
            used = 0;
        }
        previous = slot;
        if (used == 24) {
            for (int i = 1; i < 24; ++i)
                recent[i - 1] = recent[i];
            --used;
        }
        recent[used++] = pos;
        if (locked || used < 8)
            return;
        Point mean[2] = {};
        double variance = 0;
        for (int group = 0; group < 2; ++group) {
            int start = group ? used - 4 : 0;
            for (int i = start; i < start + 4; ++i) {
                mean[group].x += recent[i].x / 4;
                mean[group].z += recent[i].z / 4;
            }
            for (int i = start; i < start + 4; ++i)
                variance +=
                    (square(recent[i].x - mean[group].x) + square(recent[i].z - mean[group].z)) / 4;
        }
        const double jump = std::hypot(mean[0].x - mean[1].x, mean[0].z - mean[1].z);
        const double spread = std::sqrt(variance);
        const int span = slot - recent[0].slot;
        locked = span <= 32 && jump >= .09 && jump <= .03 * span && spread < .069 &&
                 jump > 2.25 * spread;
    }

    int update(const int32_t *raw, const int32_t *mm, double *out) {
        if (!usable(raw, mm))
            return -1;
        ++slot;
        Grid scores;
        double centered[Max];
        score(raw, centered, scores);
        const int best = step(scores);
        const double peak = *std::max_element(scores.begin(), scores.end());
        Point pos{0, 0, slot};
        int cell = 0;
        const double radius = q >= .5 && scores[best] >= 2 ? locate(best, pos, cell) : 1.;
        out[3] = q;
        out[4] = peak;
        if (q >= .5 && radius <= .18 && scores[best] >= 2) {
            weak = quiet = 0;
            observe(pos);
            if (witness && !locked)
                return 0;
            if (verify(centered, cell) < support)
                return 0;
            published = true;
            out[0] = pos.x;
            out[1] = pos.z;
            out[2] = radius;
            return 1;
        }
        ++weak;
        quiet = q < .2 && peak < 4 ? quiet + 1 : 0;
        if (quiet >= 3 || weak > 12) {
            published = locked = false;
            used = 0;
        }
        return quiet >= 3 ? 2 : (published ? 3 : 0);
    }
};
} // namespace

extern "C" {
void *construct(const double *xy, const double *bg, const double *sd, const double *w,
                const double *mm, const float *t, int gate, int clip, int motion, double cut) {
    if (gate < 0 || gate >= B)
        return nullptr;
    return new (std::nothrow) Filter(xy, bg, sd, w, mm, t, gate, clip, motion != 0, cut);
}
int advance(void *state, const int32_t *h, const int32_t *mm, double *out) {
    return static_cast<Filter *>(state)->update(h, mm, out);
}
void destroy(void *state) { delete static_cast<Filter *>(state); }
}
